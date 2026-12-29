# MLOps: training pipeline, model registry and deployment

The backend trains the no-show model on SageMaker, registers it only if it passes the evaluation gate, and deploys an approved version to a serverless endpoint with a Bedrock guardrail. Four GitHub Actions workflows drive it: `train` and `approve` are started by hand, `deploy` starts automatically after an approval, and `destroy` cleans up. Nothing runs on push.

| File | What it does |
|---|---|
| [config.yaml](config.yaml) | Names, region, instance types, risk-band settings and gate thresholds |
| [preprocess.py](preprocess.py) | Cleans the CSV, builds the 11 features, writes a stratified 80/20 split |
| [train.py](train.py) | Trains the model, picks the risk-band cut-offs, and is also the endpoint's inference script |
| [evaluate.py](evaluate.py) | Scores the test set and applies the registration gate |
| [pipeline.py](pipeline.py) | Defines and runs the SageMaker pipeline, and writes the run summary |
| [infra.py](infra.py) | CDK stacks: `noshow-access`, `noshow-training`, `noshow-serving` |
| [data/noshow.csv](data/noshow.csv) | The Kaggle dataset |
| [docs/](docs/) | [Architecture](docs/architecture.md), [decision note](docs/decision-note.md), [evidence](docs/evidence.md) |

## Prerequisites

- Python 3.11 or later (CI uses 3.11), Node.js 22 or later, Git
- AWS CLI v2 and the CDK CLI: `npm install -g aws-cdk`
- An AWS account and a GitHub account. A public repository is needed for required reviewers on a free plan.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r mlops\requirements.txt
```

## One-time setup

### AWS account
1. Turn on MFA for the root user, then create an admin IAM user with MFA and a CLI access key.
2. `aws configure --profile noshow-admin` (region `us-east-1`, output `json`).
3. In the Bedrock console in `us-east-1`, open **Amazon Nova Lite** in the playground and request access if asked.
4. Create a monthly cost budget (for example $10) with an email alert.

Check: `aws sts get-caller-identity --profile noshow-admin` prints your account ID.

### Access stack (from your laptop)
Make sure `github_repo` in [config.yaml](config.yaml) is your `<user>/<repo>`. Then, from `mlops`:

```powershell
$env:AWS_PROFILE = "noshow-admin"
cdk bootstrap
cdk deploy noshow-access --app "python infra.py"
```

Approve the IAM changes with `y`, then note the outputs **DeployRoleArn**, **AppRoleArn** and **StaffUserName**. If the deploy fails with "provider already exists", the account already has a GitHub OIDC provider. Remove it under IAM > Identity providers (only if nothing else uses it) and deploy again.

### GitHub
1. **Settings > Secrets and variables > Actions > Variables**: add `AWS_ROLE_ARN` (the DeployRoleArn) and `AWS_REGION` (`us-east-1`). These are variables, not secrets: no AWS key goes into GitHub.
2. **Settings > Environments**: create `model-approval`, tick **Required reviewers** and add yourself.

Check: the Actions tab lists `train`, `approve`, `deploy` and `destroy`.

## Run the workflows

All four start from **Actions > (workflow) > Run workflow** on `main`.

| Step | Workflow and inputs | What happens | How to check |
|---|---|---|---|
| 1. Train | `train`, `sample_fraction` = `0.1` first, then `1.0` | Tests run, the training stack is deployed, the pipeline runs Preprocess > Train > Evaluate > Gate. A passing model is registered as *PendingManualApproval* | The run summary shows the status, the gate result, the metrics and "Registered as version N". The pipeline graph is in SageMaker > Pipelines > `noshow-pipeline` |
| 2. Approve | `approve`, `version` = N, `decision` = Approved or Rejected, `note` = the reason | GitHub waits for the required reviewer, then records the decision and note on the version. An approval starts `deploy` | The summary shows "Model version N > Approved". The registry shows the status and note |
| 3. Deploy | Starts automatically after an approval. By hand: `deploy`, `version` empty for the latest approved | Deploys the endpoint config `noshow-config-vN` and the guardrail, then smoke-tests the endpoint | The summary shows the version, the endpoint config, the **Guardrail ID** and a response with a `probability` |
| 4. Roll back | `deploy`, `version` = an older approved number | The endpoint switches to that version's config | The summary and `aws sagemaker describe-endpoint --endpoint-name noshow-endpoint` show `noshow-config-v<older>`, the smoke test passes, and the app shows that version |
| 5. Clean up | `destroy`, `confirm` = `DESTROY` | Deletes the serving stack, pipeline, model versions, training stack and the S3 `noshow/` folder | SageMaker shows no endpoint, pipeline or models. CloudFormation shows only `noshow-access` and `CDKToolkit` |

**Gate-failure demo.** Set `min_roc_auc: 0.95` in [config.yaml](config.yaml), commit, push and run `train`. The run turns red at `GateFailed` with the reason, and no version is registered. Then set it back and commit.

**Final cleanup**, after marking: delete the `noshow-staff` access key and MFA device, then run `cdk destroy noshow-access --app "python infra.py"` from `mlops`.

## Run the ML steps locally

From `mlops`, with the virtual environment active. Outputs go to the git-ignored `.local` folder.

```powershell
python preprocess.py --input-dir data --output-dir ..\.local
python train.py --train ..\.local\train --model-dir ..\.local\model
python evaluate.py --model-dir ..\.local\model --test-dir ..\.local\test --output-dir ..\.local\evaluation
python evaluate.py --model-dir ..\.local\model --test-dir ..\.local\test --output-dir ..\.local\evaluation --min-auc 0.95
cdk synth --app "python infra.py"
```

The second `evaluate.py` run shows a gate failure (`"passed": 0` with the reason). From the repo root, `pytest tests.py -v` runs the 10 local tests.
