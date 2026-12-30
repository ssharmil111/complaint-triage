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
