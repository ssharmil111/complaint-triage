"""Request handling inside the SageMaker endpoint. Input: {"text": "<complaint>"}"""
import json
from pathlib import Path

import joblib


def model_fn(model_dir):
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(body, content_type="application/json"):
    if content_type.split(";")[0] != "application/json":
        raise ValueError("Content type must be application/json")
    if isinstance(body, (bytes, bytearray)):
        body = body.decode("utf-8")
    text = json.loads(body).get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("'text' must be a non-empty string")
    return text


def predict_fn(text, model):
    scores = dict(zip(model.classes_, model.predict_proba([text])[0].round(4).tolist()))
    label = max(scores, key=scores.get)
    return {"label": label, "confidence": scores[label], "scores": scores}


def output_fn(prediction, accept="application/json"):
    return json.dumps(prediction), "application/json"
