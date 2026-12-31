# Complaint triage: stage 3 (local model and gate)

Data: CFPB narratives archive, `CCDB_Export_8_November_2024_through_December_2024.csv`.
Run everything from this folder.

```
pip install -r requirements.txt
python src/prepare.py --input <path to CSV>
python src/train.py
python src/evaluate.py                       # expected: GATE: PASSED, exit code 0

# Failure test: a model trained on shuffled labels must be rejected
python src/train.py --shuffle-labels --model artifacts/bad.joblib
python src/evaluate.py --model artifacts/bad.joblib --report artifacts/evaluation_bad.json   # exit code 1

python -m pytest tests
```

Classes, sample sizes and gate limits are in `config.json`.
The test set is close to balanced. Live complaints are mostly credit reporting, so live accuracy will differ.

## Stage 4: SageMaker pipeline

```
python aws/IAC/setup_aws.py --input <path to CSV>   # role, private bucket, model registry group
python aws/pipeline.py                              # ends with a model version waiting for approval
python aws/pipeline.py --shuffle-labels             # failure test: ends at RejectModel, nothing registered
python aws/approve.py                               # list versions and their metrics
python aws/approve.py --version 1 --approve --note "Passed gate, reviewed metrics"
```

All jobs run in AWS's scikit-learn 1.2 container, so scores differ slightly from a local run on newer versions.

## Stage 5: deployment with GitHub Actions

One-time setup, which creates a role only the `main` branch of this repository can use. No AWS keys are stored in GitHub.

```
python aws/IAC/setup_github.py --repo ssharmil111/complaint-triage
```

Add the printed value as the repository variable `AWS_DEPLOY_ROLE_ARN`, then run **Actions > Test and deploy model > Run workflow**.
The workflow deploys only approved versions, checks which registry version the endpoint is serving, sends signed test requests and confirms an unsigned request gets HTTP 403.

```
python aws/invoke.py "My mortgage servicer lost my payment"
python aws/invoke.py "My mortgage servicer lost my payment" --unsigned
```

### Rollback

1. Run the same workflow with `version` set to the previous approved version.
2. SageMaker keeps the old version serving until the new configuration is healthy.
3. The run's summary must show PASS for every check, including that the endpoint serves the chosen version.
4. Mark the bad version as rejected so it cannot be redeployed: `python aws/approve.py --version <bad> --reject --note "<reason>"`.

## Stage 6: safe use of the foundation model (Amazon Bedrock)

```
python aws/IAC/setup_guardrails.py                              # one-time setup of two guardrails
python -m service.triage --sample 1                             # full flow
python -m service.triage --sample 4                             # complaint containing a prompt injection
python -m service.triage --sample 1 --simulate bad-json         # invalid output, sent to a person
python -m service.triage --sample 1 --simulate unsafe-output    # harmful output, blocked by the guardrail
python -m service.triage --sample 1 --simulate bedrock-down     # outage: still routed, no summary
python -m service.triage --sample 1 --simulate sagemaker-down   # outage: manual triage, summary still made
python -m pytest tests
```

| Control | Where | If it fails |
|---|---|---|
| Local redaction of known customer details and identifier patterns | `service/pii.py` | - |
| Bedrock guardrail masks remaining names and addresses | `mask_names` | Model is not called |
| JSON schema, and every number must appear in the complaint | `service/validation.py` | One retry, then manual review |
| Rules against promises and leaked identifiers, then an output guardrail | `check_rules`, `summarise` | Text withheld, manual review |
| Timeouts and at most two attempts per call | `build` | Manual review, with whatever part succeeded |

All names, addresses and numbers in `sample_data/` are fabricated.
With `--simulate`, outages use an unreachable address, and `bad-json` and `unsafe-output` replace the model's reply with a fixed one. All other calls are real.
