"""One interface for both text classifiers, so the rest of the app does not care which is used.

Every classifier has:   predict(text) -> {"verdict", "scam_probability", "threshold"}

verdict is one of:
  "scam"   : probability >= threshold
  "unsure" : between unsure_low and threshold (the app tells the user to be careful)
  "safe"   : below unsure_low
"""
import json
from pathlib import Path

import joblib

from .. import config
from .preprocess import normalize


def make_verdict(probability: float, threshold: float, unsure_low: float) -> str:
    if probability >= threshold:
        return "scam"
    if probability >= unsure_low:
        return "unsure"
    return "safe"


class BaselineClassifier:
    """TF-IDF + logistic regression (trained by python -m scamshield.text.baseline)."""

    def __init__(self, path: Path = config.BASELINE_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Baseline model not found at {path}. Train it first: python -m scamshield.text.baseline"
            )
        artifact = joblib.load(path)
        self.pipeline = artifact["pipeline"]
        self.threshold = artifact["threshold"]
        self.unsure_low = artifact["unsure_low"]

    def predict(self, text: str) -> dict:
        probability = float(self.pipeline.predict_proba([normalize(text)])[0, 1])
        return {
            "verdict": make_verdict(probability, self.threshold, self.unsure_low),
            "scam_probability": round(probability, 4),
            "threshold": round(self.threshold, 4),
        }


class BertClassifier:
    """Fine-tuned BERT (trained by python -m scamshield.text.bert_finetune)."""

    def __init__(self, path: Path = config.BERT_DIR):
        path = Path(path)
        if not (path / "threshold.json").exists():
            raise FileNotFoundError(
                f"BERT model not found at {path}. Train it first: python -m scamshield.text.bert_finetune"
            )
        import torch  # imported here so the baseline works without PyTorch installed
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        saved = json.loads((path / "threshold.json").read_text())
        self.threshold = saved["threshold"]
        self.unsure_low = saved["unsure_low"]
        self.max_len = saved.get("max_len", 128)

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            normalize(text), return_tensors="pt", truncation=True, max_length=self.max_len
        )
        with self._torch.no_grad():
            logits = self.model(**inputs).logits
        probability = float(self._torch.softmax(logits, dim=1)[0, 1])
        return {
            "verdict": make_verdict(probability, self.threshold, self.unsure_low),
            "scam_probability": round(probability, 4),
            "threshold": round(self.threshold, 4),
        }


def load_classifier(kind: str | None = None):
    kind = kind or config.TEXT_MODEL
    if kind == "baseline":
        return BaselineClassifier()
    if kind == "bert":
        return BertClassifier()
    raise ValueError(f"Unknown TEXT_MODEL '{kind}'. Use 'baseline' or 'bert'.")
