"""Train the classifier. --shuffle-labels makes a deliberately bad model for the gate test."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


def train(df: pd.DataFrame, shuffle_labels: bool = False, seed: int = 42):
    y = df["label"]
    if shuffle_labels:
        y = y.sample(frac=1, random_state=seed)
    model = make_pipeline(
        # Letters only, so CFPB redaction marks (XXXX) and numbers are ignored.
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000, sublinear_tf=True,
                        stop_words="english", token_pattern=r"(?u)\b(?!x+\b)[a-zA-Z]{2,}\b"),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
    )
    return model.fit(df["text"], y.to_numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--model", default="artifacts/model.joblib")
    p.add_argument("--shuffle-labels", action="store_true")
    a = p.parse_args()
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(train(pd.read_csv(a.train), a.shuffle_labels), a.model)
    print("saved", a.model)
