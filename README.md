# Bank complaint triage on AWS

A custom model sorts bank complaints and routes them to the right team. A managed foundation model then drafts a handover note, with personal data removed first and every reply checked before an agent sees it.

- [Technical decision note](docs/decision_note.pdf)
- [Proposal](docs/proposal.md)

![Architecture](docs/complaint-triage-architecture.png)

## Repository

| Path | Contents |
|---|---|
| `src/` | Data preparation, training, evaluation gate and endpoint code |
| `aws/` | Pipeline, model approval, deployment and endpoint calls |
| `aws/IAC/` | Scripts that create, check and delete the AWS resources |
| `.github/workflows/deploy.yml` | Tests on every push, plus the separate deployment workflow |
| `service/` | Redaction, Bedrock calls, output checks and failure handling |
| `sample_data/` | Synthetic complaints. Every personal detail is fabricated |
| `tests/` | Automated tests, which need no AWS access |

## Setup

Needs Python 3.11 or 3.12, and AWS credentials for a user allowed to create these resources. Run everything from the repository root.

```
python -m venv .venv
.venv\Scripts\activate            # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests
```

**Data:** download `CCDB_Export_8_November_2024_through_December_2024` from the [CFPB narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) and put the CSV in `data/`. It is not stored in this repository.

## Run

**1. Local model and gate failure test**

```
python src/prepare.py --input data/CCDB_Export_8_November_2024_through_December_2024.csv
python src/train.py
python src/evaluate.py                       # GATE: PASSED, exit code 0
python src/train.py --shuffle-labels --model artifacts/bad.joblib
python src/evaluate.py --model artifacts/bad.joblib --report artifacts/evaluation_bad.json   # REJECTED, exit code 1
```

**2. Cloud pipeline and approval**

```
python aws/IAC/setup_aws.py --input data/CCDB_Export_8_November_2024_through_December_2024.csv
python aws/pipeline.py                       # registers a version waiting for approval
python aws/pipeline.py --shuffle-labels      # ends at RejectModel, nothing registered
python aws/approve.py                        # list versions and metrics
python aws/approve.py --version 1 --approve --note "Passed gate, reviewed metrics"
```

**3. Deployment**

```
python aws/IAC/setup_github.py --repo <owner>/<repo>
```

Add the printed value as the GitHub repository variable `AWS_DEPLOY_ROLE_ARN`. Then run **Actions > Test and deploy model > Run workflow**. To roll back, run it again with an earlier approved version number.

```
python aws/invoke.py "My mortgage servicer lost my payment"
python aws/invoke.py "My mortgage servicer lost my payment" --unsigned   # HTTP 403
```

**4. Triage service**

```
python aws/IAC/setup_guardrails.py
python -m service.triage --sample 1
python -m service.triage --sample 4                             # complaint containing a prompt injection
python -m service.triage --text "My mortgage servicer lost my payment"
python -m service.triage --sample 1 --simulate bad-json
python -m service.triage --sample 1 --simulate unsafe-output
python -m service.triage --sample 1 --simulate bedrock-down
python -m service.triage --sample 1 --simulate sagemaker-down
python -m service.evaluate_fm                                   # live test on 20 synthetic complaints
```

`setup_guardrails.py` also reports which made-up names the guardrail recognises without the local rules.

With `--simulate`, outages use an unreachable address, and `bad-json` and `unsafe-output` replace the model's reply with a fixed one. All other calls are real.

**5. Clean up**

```
python aws/IAC/cleanup.py            # lists what would be deleted
python aws/IAC/cleanup.py --delete
```

## Evidence

| Criterion | Evidence |
|---|---|
| Cloud pipeline, evaluation gate and failure test | [Good model passes, bad model rejected](evidence/pipeline_pass_and_reject.png), [transcript](evidence/pipeline_transcript.txt), [local rejection](evidence/gate_rejected_local.png) |
| Registry, versioning and approval | [Version 2 pending](evidence/registry_pending.png), [both versions approved](evidence/registry_approved.png) |
| CI/CD deployment and deployed model verification | [Version 2 deployment](evidence/deployment_summary.png), [workflow](.github/workflows/deploy.yml) |
| Authenticated inference | [Signed and unsigned requests](evidence/authenticated_inference.png), [HTTP 403](evidence/unsigned_403.png) |
| Rollback, rehearsed live | [Version 1 restored](evidence/rollback_summary.png), [decision note](docs/decision_note.pdf) |
| Foundation model integration and PII masking | [Full flow](evidence/fm_sample1.png), [prompt injection ignored](evidence/fm_prompt_injection.png) |
| Output validation | [Invalid reply rejected](evidence/fm_bad_json.png) |
| Output safety | [Unsafe reply blocked](evidence/fm_unsafe_output.png) |
| Dependency failure | [Bedrock unavailable](evidence/fm_bedrock_down.png) |
| Safety evaluation on 20 synthetic complaints | [Results](evidence/fm_evaluation.json) |
| Demonstration video | TODO: add link |

**A problem found in testing:** the first live run [let a bank agent's name reach the model](evidence/pii_before_fix.png), because the guardrail did not recognise it. A local name rule now masks such names first. The [later run](evidence/fm_sample1.png) and the evaluation show the result.

## Reused code and contributions

- **Workshop code:** TODO: say which parts were reused, or "none".
- **AI assistance:** most of the code and documentation was drafted with Claude (Anthropic), then run and checked by the author.
- **Author's work:** choice of use case and dataset, the architecture diagram, AWS and GitHub setup, running the pipelines, reviewing and approving models, the deployment and rollback, and live testing.
- **Open-source packages:** scikit-learn, pandas, joblib, boto3, pydantic and pytest.
