"""Clean the CFPB export and write train.csv and test.csv.

python src/prepare.py --input <export.csv> --out data
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

TEXT, LABEL = "Consumer complaint narrative", "Product"


def normalise(s: pd.Series) -> pd.Series:
    """Lower-case and drop CFPB redaction marks, digits and punctuation."""
    return (s.str.lower().str.replace(r"x{2,}|\d+", " ", regex=True)
            .str.replace(r"[\W_]+", " ", regex=True).str.strip())


def prepare(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df[TEXT].notna() & df[LABEL].isin(cfg["classes"])].copy()
    df["text"] = df[TEXT].str.replace(r"\s+", " ", regex=True).str.strip()
    df["label"] = df[LABEL].map(cfg["classes"])
    df = df[df["text"].str.len().between(cfg["min_chars"], cfg["max_chars"])]

    # Identical text filed under different products has no reliable label.
    df["key"] = normalise(df["text"])
    df = df[df.groupby("key")["label"].transform("nunique") == 1]
    df = df.drop_duplicates("key")

    # Many complaints reuse a template. Keep each template on one side of the split.
    df["group"] = df["key"].str[:80]
    df = df.sample(frac=1, random_state=cfg["seed"]).groupby("label").head(cfg["max_per_class"])
    split = GroupShuffleSplit(1, test_size=cfg["test_size"], random_state=cfg["seed"])
    tr, te = next(split.split(df, groups=df["group"]))
    return df.iloc[tr], df.iloc[te]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="data")
    p.add_argument("--config", default="config.json")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    raw = pd.read_csv(a.input, dtype=str, usecols=[TEXT, LABEL, "Complaint ID"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in zip(("train", "test"), prepare(raw, cfg)):
        part[["Complaint ID", "text", "label"]].to_csv(out / f"{name}.csv", index=False)
        print(name, len(part), part["label"].value_counts().to_dict())
