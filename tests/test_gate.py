import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from evaluate import evaluate, gate
from prepare import LABEL, TEXT, prepare
from train import train

LIMITS = {"min_macro_f1": 0.80, "min_class_recall": 0.70}
WORDS = {"mortgage": "escrow foreclosure home servicer", "credit_card": "card annual fee rewards",
         "student_loan": "tuition university forbearance degree"}


def synthetic(n):
    return pd.DataFrame([{"text": f"complaint about {w} case", "label": k}
                         for k, w in WORDS.items() for _ in range(n)])


def test_good_model_passes():
    assert gate(evaluate(train(synthetic(30)), synthetic(10)), LIMITS) == []


def test_shuffled_label_model_is_rejected():
    assert gate(evaluate(train(synthetic(30), shuffle_labels=True), synthetic(10)), LIMITS)


def test_one_neglected_class_is_rejected_despite_good_average():
    reasons = gate({"macro_f1": 0.88, "min_class_recall": 0.55}, LIMITS)
    assert len(reasons) == 1 and "min_class_recall" in reasons[0]


def test_nan_metric_is_rejected():
    assert gate({"macro_f1": float("nan"), "min_class_recall": 0.9}, LIMITS)


def test_prepare_removes_duplicates_and_conflicts():
    cfg = {"classes": {"Mortgage": "mortgage", "Credit card": "credit_card"}, "max_per_class": 100,
           "min_chars": 5, "max_chars": 500, "test_size": 0.2, "seed": 1}
    names = ["alpha", "bravo", "delta", "gamma", "omega", "sigma"]
    rows = [(f"{n} payment problem", "Mortgage") for n in names]
    rows += [("ALPHA payment problem!", "Mortgage"), ("same text here", "Mortgage"),
             ("same text here", "Credit card"), (None, "Mortgage")]
    tr, te = prepare(pd.DataFrame(rows, columns=[TEXT, LABEL]), cfg)
    assert len(tr) + len(te) == 6
    assert not set(tr["key"]) & set(te["key"])
