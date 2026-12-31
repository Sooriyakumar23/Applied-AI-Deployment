# Evidence

Screenshots for each rubric item. Every image is in [evidence_image/](evidence_image/). To add one, save your screenshot over the file with the **same name** (PNG). Until then a "Screenshot missing" placeholder is shown.

**Demo video (5 minutes or less):** https://drive.google.com/file/d/1hCDy2eksrl4zm_gqO4lR_5flKlg_89oj/view?usp=drive_link

## A. Model deployment and inference (50)

### A1. Automated cloud ML pipeline (10 marks)

**`train` run summary: status, gate result, metrics and registered version**

![train run summary: status, gate result, metrics and registered version](evidence_image/a1-train-run-summary.png)

**SageMaker pipeline graph with every step green**

![SageMaker pipeline graph with every step green](evidence_image/a1-pipeline-graph.png)

### A2. Evaluation-based registration gate and failure test (10 marks)

**`pytest tests.py -v` with 10 passing (noise, weak and regressed models rejected)**

![pytest tests.py -v with 10 passing (noise, weak and regressed models rejected)](evidence_image/a2-pytest-passing.png)

### A3. Model registry, versioning and approval (10 marks)

**`noshow-models` showing several versions and their statuses**

![noshow-models showing several versions and their statuses](evidence_image/a3-registry-versions.png)

**`approve` run waiting for the required reviewer**

![approve run waiting for the required reviewer](evidence_image/a3-approve-waiting.png)

### A4. Separate CI/CD deployment workflow (10 marks)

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

A live rollback is not required. The procedure and how to verify it are in the [decision note](decision-note.md) (rollback section).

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

### B4. Output safety and guardrails (8 marks)

**A prompt-injection note blocked, with the red warning and no reminder**

![A prompt-injection note blocked, with the red warning and no reminder](evidence_image/b4-prompt-injection-blocked.png)

**`noshow-guardrail` configuration in Bedrock**

![noshow-guardrail configuration in Bedrock](evidence_image/b4-guardrail-config.png)

### B5. Safe dependency failure handling (6 marks)

**`ENDPOINT_NAME=wrong` giving the rule-based estimate**

![ENDPOINT_NAME=wrong giving the rule-based estimate](evidence_image/b5-endpoint-fallback.png)

**`BEDROCK_MODEL_ID=wrong` giving "AI service unavailable"**

![BEDROCK_MODEL_ID=wrong giving "AI service unavailable"](evidence_image/b5-bedrock-unavailable.png)

## C. Documentation and reproducibility (10)

### C1. Architecture diagram (3 marks)

See [architecture.md](architecture.md).

### C2. Repository, configuration and execution instructions (3 marks)

See [README](../../README.md), [mlops/README](../README.md), [app/README](../../app/README.md), [config.yaml](../config.yaml) and [.github/workflows](../../.github/workflows).

### C3. Demonstration and supporting evidence (4 marks)

The demo video (link at the top) and this page.
