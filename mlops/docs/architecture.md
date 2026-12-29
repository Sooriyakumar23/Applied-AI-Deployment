# Architecture

```mermaid
flowchart TD
    subgraph gh["GitHub Actions: OIDC sign-in, no stored AWS keys"]
        train["train workflow<br/>manual, runs the tests first"]
        approve["approve workflow<br/>manual, required reviewer"]
        deploy["deploy workflow<br/>automatic after approval,<br/>manual to redeploy or roll back"]
    end

    subgraph pipe["SageMaker pipeline: noshow-pipeline"]
        pre["Preprocess"] --> tr["Train"] --> ev["Evaluate"] --> gate{"Gate<br/>ROC-AUC, recall,<br/>no regression"}
    end

    train --> pre
    gate -->|fail| failed["GateFailed<br/>no version registered"]
    gate -->|pass| reg[("Model registry: noshow-models<br/>version N, PendingManualApproval")]
    approve -->|"Approved or Rejected, with a note"| reg
    approve -->|"on Approved, starts"| deploy
    reg -->|"approved version"| deploy
    deploy --> ep["Serverless endpoint: noshow-endpoint<br/>config noshow-config-vN"]
    deploy --> gr["Bedrock guardrail: noshow-guardrail"]

    subgraph laptop["Staff laptop"]
        staff(["Front-desk staff"]) -->|"6-digit MFA code"| app["Streamlit app"]
    end

    app -->|"STS AssumeRole with MFA, 30-minute session"| role["noshow-app-role"]
    app -->|"signed request: 11 features"| ep
    app -->|"redacted note, band and risk factors"| fm["Bedrock: Amazon Nova Lite"]
    gr -.->|"screens the note and the reply"| fm
```

## How it flows

1. **Train (manual).** The `train` workflow runs the 10 local tests, deploys the training stack with CDK, uploads the dataset to S3 and starts the SageMaker pipeline. Preprocess cleans the data and makes a stratified 80/20 split, Train fits the model and picks the risk-band cut-offs on a validation split, and Evaluate scores it on the held-out test set.
2. **Gate.** The condition step registers the model only if it passes the release criteria. A failing model stops at `GateFailed` with the reason, and no version is registered.
3. **Approve (manual).** A required reviewer approves or rejects the pending version in the `approve` workflow. The decision and its reason are recorded on the version.
4. **Deploy (automatic).** An approval starts the `deploy` workflow. It deploys the approved version to the serverless endpoint and updates the guardrail. It then smoke-tests the endpoint and reports which version is live. Running it by hand with an older version number rolls back.
5. **Use.** Staff sign in to the local Streamlit app with an MFA code and get a 30-minute session. The app scores the appointment on the endpoint. For medium and high risk it asks Nova Lite, behind the guardrail, to draft a reminder, after removing personal details from the note.

## Identities

| Identity | Used by | Can do | Cannot do |
|---|---|---|---|
| `noshow-github-deploy` (role) | GitHub Actions, through OIDC, and only for this repository | Deploy CDK stacks, run the pipeline, approve and delete model versions, invoke the endpoint for the smoke test | Be used from any other repository, or without a GitHub token |
| `noshow-sagemaker-role` (role) | SageMaker processing, training and the endpoint | Read and write the SageMaker S3 bucket, pull the scikit-learn container, write logs | Be assumed by people |
| `noshow-staff` (user) | The staff member's laptop profile | Ask for a `noshow-app-role` session, and only with a valid MFA code | Call SageMaker or Bedrock directly |
| `noshow-app-role` (role) | The Streamlit app, for at most 30 minutes per sign-in | Invoke and describe `noshow-endpoint`, call Bedrock models, apply the guardrail | Touch the pipeline, registry, S3 or any other endpoint |
