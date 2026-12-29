# Technical decision note

**Use case.** Hospital front-desk staff want to know which appointments are likely to be missed and to send the right reminder. A custom ML model predicts the no-show risk and sorts appointments into low (no contact), medium (confirmation SMS) and high (call two days before). For medium and high risk, a managed foundation model drafts the SMS and call script. **Data:** the public Kaggle *Medical Appointment No Shows* dataset (110,527 appointments, 20.2% no-shows, patient IDs already anonymised). All names, phones and NICs used in testing are fabricated. **Platform:** AWS (SageMaker, Bedrock, CDK) with GitHub Actions.

**Architecture choices.**
- **Serverless SageMaker endpoint.** Requests are occasional, so paying per request beats an always-on instance.
- **CDK.** Every role, stack and the guardrail is code, so any account can be rebuilt the same way.
- **GitHub OIDC.** No AWS keys are stored in GitHub. The deploy role trusts only this repository.
- **Local Streamlit app with MFA.** There is no public website to secure, and each session is a 30-minute STS session.
- **Logistic regression.** It is simple, fast and explainable, and its probabilities stay realistic because there are no class weights. A same-day flag and log lead time are derived inside the pipeline: same-day appointments are missed about 5% of the time against 23-33% otherwise, and without these features the model ranked worse than lead time alone (test ROC-AUC 0.659 against 0.699).

**Registration criteria (automatic gate, on the held-out test set).**

| Criterion | Threshold | Why |
|---|---|---|
| ROC-AUC | at least 0.65 | A floor well above chance (0.5) that a broken or noise-trained model cannot reach. The local tests show a noise model scores about 0.50 and is rejected. |
| Recall at the medium cut-off | at least 0.55 | Staff must reach more than half of the real no-shows. The cut-off targets 0.60 on validation, with 0.05 allowed for the drop on new data. |
| Regression against the approved model | ROC-AUC at most 0.02 lower | A retrained model may not quietly replace a better one. |

The current model scores test ROC-AUC 0.721, recall 0.594 and precision 0.334, with 15% of appointments in the high band. It also beats the lead-time-only ranking (0.699). For production, the AUC floor should rise to that baseline.

**Release criteria.** A model that passes the gate is registered as *PendingManualApproval*. A required GitHub reviewer approves or rejects it, with a note, and the note is stored on the version. Only *Approved* versions can be deployed, and the deploy fails unless the smoke test returns a probability.

**FM safety controls.**
1. **Data minimisation.** The FM gets the band, the risk, the action, the time and plain risk factors. It never gets health fields.
2. **Redaction.** Emails, Sri Lankan NICs, phones and the patient's name are replaced with placeholders before the call. The first name is added back only after the reply.
3. **Input guardrail.** The note is sent as guarded content. Prompt attacks, medical topics, medical words and harmful content are blocked.
4. **Output validation.** The reply must parse into the Pydantic `Draft` schema (SMS of 10-160 characters). `check_draft` then rejects medical terms, identifiers and a call script that doesn't match the band, and the FM gets one retry.
5. **Output guardrail.** Bedrock filters the reply for the same categories and anonymises PII.
6. **Access.** Only MFA-backed, time-limited, least-privilege credentials can call the endpoint or Bedrock.

**Failure handling.** If the endpoint fails, the app shows a clearly labelled rule-based estimate (high if booked more than 14 days ahead, otherwise medium). If Bedrock is unavailable, blocks the draft or fails validation twice, staff get a fixed safe template, and a status line says which case applied. An expired session sends the user back to sign-in. AWS calls time out after 5 s to connect and 60 s to read, with at most 2 retries. A gate failure stops the pipeline before registration, and the train workflow turns red.

**Rollback and verification.** Every approved version stays in the registry. To roll back, run the `deploy` workflow by hand with the older version number. CDK points `noshow-endpoint` at a new endpoint config, `noshow-config-v<N>`, built from that version. **Verify** in four places: the deploy summary, `aws sagemaker describe-endpoint` (which must show `noshow-config-v<N>`), the smoke test passing, and the model version shown in the app. A bad version can also be set to *Rejected* with `aws sagemaker update-model-package`, and the deploy workflow then refuses it.
