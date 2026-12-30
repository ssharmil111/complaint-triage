"""Score a model and apply the registration gate. Exits 1 if the gate rejects it."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def evaluate(model, df: pd.DataFrame) -> dict:
    labels = sorted(df["label"].unique())
    pred = model.predict(df["text"])
    rec = recall_score(df["label"], pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(df["label"], pred)),
        "macro_f1": float(f1_score(df["label"], pred, average="macro")),
        "min_class_recall": float(rec.min()),
        "class_recall": dict(zip(labels, map(float, rec))),
        "confusion_matrix": {"labels": labels,
                             "rows": confusion_matrix(df["label"], pred, labels=labels).tolist()},
    }


def gate(metrics: dict, limits: dict) -> list[str]:
    """Return the reasons for rejection. An empty list means the model passes."""
    return [f"{m} {metrics[m]:.3f} is below {limits[k]:.2f}"
            for m, k in (("macro_f1", "min_macro_f1"), ("min_class_recall", "min_class_recall"))
            if not metrics[m] >= limits[k]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--report", default="artifacts/evaluation.json")
    p.add_argument("--config", default="config.json")
    p.add_argument("--report-only", action="store_true",
                   help="always exit 0; in SageMaker the pipeline's gate step decides")
    a = p.parse_args()
    m = evaluate(joblib.load(a.model), pd.read_csv(a.test))
    reasons = gate(m, json.loads(Path(a.config).read_text())["gate"])
    m["gate"] = {"passed": not reasons, "reasons": reasons}
    Path(a.report).write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
    print("GATE:", "REJECTED - " + "; ".join(reasons) if reasons else "PASSED")
    sys.exit(bool(reasons) and not a.report_only)
