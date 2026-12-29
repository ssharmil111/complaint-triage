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
