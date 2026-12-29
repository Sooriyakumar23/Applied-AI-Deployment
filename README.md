# No-show assistant

Predicts which hospital appointments are likely to be missed and drafts safe reminder messages for front-desk staff. A custom scikit-learn model, trained and released through a SageMaker pipeline with an evaluation gate and manual approval, scores each appointment as low, medium or high risk. For medium and high risk, Amazon Nova Lite on Bedrock drafts the SMS and call script, behind PII redaction, a Bedrock guardrail and output validation.

Built for the *Applied AI Deployment* continuous assessment (MSc in Data Science and AI, University of Moratuwa).

## Where to start

| Part | Contents |
|---|---|
| [mlops/README.md](mlops/README.md) | AWS and GitHub setup, then the train, approve, deploy, rollback and destroy workflows, and running the ML steps locally |
| [app/README.md](app/README.md) | Staff MFA setup, `.env`, running the Streamlit app and the demo inputs |
| [Architecture diagram](mlops/docs/architecture.md) | The end-to-end flow and the four AWS identities |
| [Decision note](mlops/docs/decision-note.md) | Architecture choices, release criteria, FM safety controls, failure handling and rollback |
| [Evidence](mlops/docs/evidence.md) | Links to workflow runs, screenshots and the demo video for each rubric item |

The 10 local tests (registration gate, risk bands, PII redaction and draft validation) run with:

```powershell
pip install -r mlops\requirements.txt -r app\requirements.txt
pytest tests.py -v
```

## Repository layout

```
.github/workflows/   train, approve, deploy and destroy workflows
mlops/               pipeline code, CDK infrastructure, config, dataset and docs
app/                 Streamlit app and its AWS services
tests.py             local tests
```

No credentials are committed. GitHub signs in to AWS through OIDC, and the app's settings live in the git-ignored `app/.env`.

## Data

[Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (Kaggle, CC BY-NC-SA 4.0), 110,527 appointments with patient IDs already anonymised. All names, phone numbers and NICs used in testing are fabricated.

## Reused code, AI assistance and own contributions

- **Reused code:** none copied. The project uses the public SageMaker Python SDK, AWS CDK, boto3, scikit-learn and Streamlit libraries as documented.
- **AI assistance:** the work followed a 20-commit build guide. Claude (Anthropic), working in Claude Code, wrote the code and documentation one commit at a time, following the guide. It also ran each local check and proposed the same-day feature fix after comparing the model with a lead-time baseline.
- **Own contributions:** choosing the use case, dataset and design; directing each step; reviewing every change; deciding on the fixes; making every commit; and setting up, running and verifying the AWS and GitHub deployment and the demo.
