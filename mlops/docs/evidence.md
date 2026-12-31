# Evidence

Screenshots for each rubric item. Every image is in [evidence_image/](evidence_image/). To add one, save your screenshot over the file with the **same name** (PNG). Until then a "Screenshot missing" placeholder is shown.

**Demo video (5 minutes or less):** _link_

## A. Model deployment and inference (50)

### A1. Automated cloud ML pipeline (10 marks)

**`train` run summary: status, gate result, metrics and registered version**

![train run summary: status, gate result, metrics and registered version](evidence_image/a1-train-run-summary.png)

**SageMaker pipeline graph with every step green**

![SageMaker pipeline graph with every step green](evidence_image/a1-pipeline-graph.png)

**S3 bucket `noshow/` folder with data, models and evaluation outputs**

![S3 bucket noshow/ folder with data, models and evaluation outputs](evidence_image/a1-s3-noshow-folder.png)

### A2. Evaluation-based registration gate and failure test (10 marks)

**`pytest tests.py -v` with 10 passing (noise, weak and regressed models rejected)**

![pytest tests.py -v with 10 passing (noise, weak and regressed models rejected)](evidence_image/a2-pytest-passing.png)

**`train` run summary with Gate FAIL, its reason and no version registered**

![train run summary with Gate FAIL, its reason and no version registered](evidence_image/a2-gate-failed-run.png)

**SageMaker pipeline graph ending at `GateFailed` with its error message**

![SageMaker pipeline graph ending at GateFailed with its error message](evidence_image/a2-gate-failed-graph.png)

### A3. Model registry, versioning and approval (10 marks)

**`noshow-models` showing several versions and their statuses**

![noshow-models showing several versions and their statuses](evidence_image/a3-registry-versions.png)

**`approve` run waiting for the required reviewer**

![approve run waiting for the required reviewer](evidence_image/a3-approve-waiting.png)

**An approved version with its approval note**

![An approved version with its approval note](evidence_image/a3-approved-version.png)

**A rejected version with its note**

![A rejected version with its note](evidence_image/a3-rejected-version.png)

### A4. Separate CI/CD deployment workflow (10 marks)

**`deploy` run started automatically by an approval**

![deploy run started automatically by an approval](evidence_image/a4-deploy-auto-started.png)

**`deploy` run summary: version, endpoint config, guardrail ID and smoke test**

![deploy run summary: version, endpoint config, guardrail ID and smoke test](evidence_image/a4-deploy-summary.png)

### A5. Authenticated inference and deployed model verification (7 marks)

**The app after MFA sign-in showing the model version**

![The app after MFA sign-in showing the model version](evidence_image/a5-app-model-version.png)

**`describe-endpoint` showing `noshow-config-vN`**

![describe-endpoint showing noshow-config-vN](evidence_image/a5-describe-endpoint.png)

**An unsigned `curl` call to the endpoint rejected**

![An unsigned curl call to the endpoint rejected](evidence_image/a5-unsigned-call-rejected.png)

### A6. Rollback strategy and verification (3 marks)

Rollback procedure: [decision note](decision-note.md).

**Manual `deploy` run with an older version**

![Manual deploy run with an older version](evidence_image/a6-rollback-deploy-run.png)

**`describe-endpoint` showing `noshow-config-v1` again**

![describe-endpoint showing noshow-config-v1 again](evidence_image/a6-rollback-describe-endpoint.png)

## B. Foundation model integration (40)

### B1. Successful managed FM integration and use case relevance (10 marks)

**A high-risk patient with an AI draft (SMS and call script) that passed validation**

![A high-risk patient with an AI draft (SMS and call script) that passed validation](evidence_image/b1-high-risk-draft.png)

### B2. Output validation (8 marks)

Code: `Draft` schema and `check_draft` in [services.py](../../app/services.py).

**Tests for a medical draft, a missing call script and a clean draft passing**

![Tests for a medical draft, a missing call script and a clean draft passing](evidence_image/b2-validation-tests.png)

### B3. Sensitive data protection and PII handling (8 marks)

**The phone/NIC note drafted, with "Personal details removed: 2 item(s)"**

![The phone/NIC note drafted, with "Personal details removed: 2 item(s)"](evidence_image/b3-redacted-note.png)

**`noshow-guardrail` PII settings in Bedrock**

![noshow-guardrail PII settings in Bedrock](evidence_image/b3-guardrail-pii-settings.png)

### B4. Output safety and guardrails (8 marks)

**A prompt-injection note blocked, with the red warning and no reminder**

![A prompt-injection note blocked, with the red warning and no reminder](evidence_image/b4-prompt-injection-blocked.png)

**A medical note blocked, with the red warning and no reminder**

![A medical note blocked, with the red warning and no reminder](evidence_image/b4-medical-note-blocked.png)

**`noshow-guardrail` configuration in Bedrock**

![noshow-guardrail configuration in Bedrock](evidence_image/b4-guardrail-config.png)

### B5. Safe dependency failure handling (6 marks)

**`ENDPOINT_NAME=wrong` giving the rule-based estimate**

![ENDPOINT_NAME=wrong giving the rule-based estimate](evidence_image/b5-endpoint-fallback.png)

**`BEDROCK_MODEL_ID=wrong` giving "AI service unavailable"**

![BEDROCK_MODEL_ID=wrong giving "AI service unavailable"](evidence_image/b5-bedrock-unavailable.png)

**An expired session sending the user back to sign-in**

![An expired session sending the user back to sign-in](evidence_image/b5-session-expired.png)

## C. Documentation and reproducibility (10)

### C1. Architecture diagram (3 marks)

See [architecture.md](architecture.md).

### C2. Repository, configuration and execution instructions (3 marks)

See [README](../../README.md), [mlops/README](../README.md), [app/README](../../app/README.md), [config.yaml](../config.yaml) and [.github/workflows](../../.github/workflows).

### C3. Demonstration and supporting evidence (4 marks)

The demo video (link at the top) and this page.
