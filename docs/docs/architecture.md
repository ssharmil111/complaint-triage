# Architecture

The system helps agents at a retail bank sort complaints. A custom model picks the product category and team. A foundation model drafts a handover note. The agent makes the final decision.

![Architecture](architecture.png)

Everything runs in AWS Mumbai (`ap-south-1`), except the tests and deployment jobs, which run on GitHub, and the triage service, which runs as a command-line prototype.

## 1. Train and register

`aws/pipeline.py` creates and starts a SageMaker pipeline.

| Step | What it does | Output |
|---|---|---|
| Prepare | Cleans the CFPB data, removes duplicates and splits it | Train and test files in S3 |
| Train | Fits TF-IDF with logistic regression | `model.tar.gz`, including its inference code |
| Evaluate | Scores the model on the test set | `evaluation.json` |
| Gate | Checks macro F1 >= 0.80 and every class recall >= 0.70 | Pass or fail |
| Register or RejectModel | Adds a version as `PendingManualApproval`, or stops the run | Registry version, or nothing |

A person then reviews the metrics and approves or rejects the version with `aws/approve.py`.

## 2. Release

`.github/workflows/deploy.yml` is separate from the training pipeline.

1. Tests run on every push. A deployment is started by hand and runs only if the tests pass.
2. GitHub gets temporary AWS access through OpenID Connect. Only this repository's `main` branch can use the role.
3. `aws/deploy.py` picks the newest approved version, or the version number given. It refuses versions that are not approved.
4. It updates the serverless endpoint, then checks that the endpoint serves that exact registry version, that three signed requests get the right label and that an unsigned request gets HTTP 403.

Entering an earlier approved version number performs a rollback through the same steps.

## 3. Handle a complaint

`service/triage.py` runs these steps in order.

| Step | What it does | If it fails |
|---|---|---|
| Local redaction | Masks known customer details, introduced names and identifier patterns before any AWS call | - |
| Classify | Sends the redacted text to the SageMaker endpoint with a signed request | Manual Triage |
| Confidence check | Accepts a category only at 0.60 or higher | Manual Triage |
| Input guardrail | Masks remaining names and addresses | Foundation model is not called |
| Length check | Skips the summary for complaints under 200 characters | - |
| Foundation model | Asks Amazon Nova Lite for a JSON handover note | Complaint is still routed, without a note |
| Validation | Checks the schema, and that every number appears in the complaint | One retry, then manual review |
| Output safety | Local rules, then an output guardrail | Note is withheld, manual review |

## Main design choices

| Choice | Reason |
|---|---|
| Logistic regression | Met the release limits, cheap to retrain and easy to explain |
| Serverless endpoint | No compute charge while idle. The first call after a quiet period is slower |
| Manual approval and manual release | A person is accountable for what goes live |
| Two layers of PII masking | In testing, the guardrail alone missed a name |
| Fixed guardrail version | Later edits cannot change the live service |

## Security

- The S3 bucket blocks all public access.
- The endpoint accepts only signed AWS requests.
- The GitHub role can read the registry and manage only `complaint-triage` endpoints. It cannot approve models.
- No AWS keys are stored in the repository or in GitHub. `aws_outputs.json` and the data are ignored by Git.
- Errors are reported by type only, so messages cannot expose account or customer details.

## Known limits

- The SageMaker role uses a broad AWS managed policy, which should be narrowed for production.
- The service has no user interface, queue or monitoring.
- The training data is from the US and the test set is roughly balanced, so live results will differ.
