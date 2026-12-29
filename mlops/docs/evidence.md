# Evidence

One row per rubric item. The **Evidence** column says what proves it, and the **Link** column points to the workflow run, screenshot or file. Put screenshots in a `mlops/docs/screenshots/` folder and link them here.

**Demo video (5 minutes or less):** _link_

## A. Model deployment and inference (50)

| Rubric item | Marks | Evidence | Link |
|---|---|---|---|
| Automated cloud ML pipeline | 10 | `train` run summary (status, gate, metrics, version), the SageMaker pipeline graph with every step green, and the S3 `noshow/` folder | |
| Evaluation-based registration gate and failure test | 10 | `pytest tests.py -v` with 10 passing (noise, weak and regressed models rejected), and a `train` run ending at `GateFailed` with its reason and no new version | |
| Model registry, versioning and approval | 10 | `noshow-models` showing several versions and statuses, the `approve` run waiting for the required reviewer, an approved version with its note, and a rejected version | |
| Separate CI/CD deployment workflow | 10 | The `deploy` run started automatically by an approval, and its summary (version, endpoint config, guardrail ID, smoke test) | |
| Authenticated inference and deployed model verification | 7 | The app after MFA sign-in showing the model version, `describe-endpoint` showing `noshow-config-vN`, and the unsigned `curl` call rejected | |
| Rollback strategy and verification | 3 | [Decision note](decision-note.md) (rollback section), and a manual `deploy` run with an older version showing `noshow-config-v1` again | |

## B. Foundation model integration (40)

| Rubric item | Marks | Evidence | Link |
|---|---|---|---|
| Successful managed FM integration and use case relevance | 10 | A high-risk patient with an AI draft (SMS and call script) that "passed validation" | |
| Output validation | 8 | The `Draft` schema and `check_draft` in [services.py](../../app/services.py), and the tests for a medical draft, a missing call script and a clean draft | |
| Sensitive data protection and PII handling | 8 | The expander showing `[PHONE]` and `[NIC]` in the redacted note, `test_pii_is_redacted`, and the guardrail's PII settings | |
| Output safety and guardrails | 8 | The prompt-injection and medical notes blocked with the template shown, and the `noshow-guardrail` configuration in Bedrock | |
| Safe dependency failure handling | 6 | `ENDPOINT_NAME=wrong` giving the rule-based estimate, `BEDROCK_MODEL_ID=wrong` giving "AI service unavailable", and an expired session | |

## C. Documentation and reproducibility (10)

| Rubric item | Marks | Evidence | Link |
|---|---|---|---|
| Architecture diagram | 3 | [architecture.md](architecture.md) | [architecture.md](architecture.md) |
| Repository, configuration and execution instructions | 3 | [README](../../README.md), [mlops/README](../README.md), [app/README](../../app/README.md), [config.yaml](../config.yaml), [.github/workflows](../../.github/workflows) | [README](../../README.md) |
| Demonstration and supporting evidence | 4 | The demo video, and this page | |
