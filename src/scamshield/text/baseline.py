"""Stage 1: the TF-IDF + logistic regression baseline.

Run from the project root:   python -m scamshield.text.baseline

Why a baseline first? It is fast, easy to explain, and gives a number that BERT must beat.
Interview line: "BERT improved recall from X to Y over my TF-IDF baseline."

Two kinds of features are combined:
  - word TF-IDF (single words and word pairs): captures phrases like "click here"
  - character TF-IDF (3-5 letter pieces): survives spelling changes like "kyc", "k.y.c", "kycc"
    and Hinglish spelling variations, which matter a lot for Indian scam messages.
"""
import json

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

from .. import config
from ..data import load_training_data, split_data
from ..metrics import binary_report, pick_threshold, pick_unsure_low
from .preprocess import normalize


def build_pipeline() -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ]
    )
    # class_weight="balanced": mistakes on the rarer class (scam) cost more.
    classifier = LogisticRegression(max_iter=2000, class_weight="balanced")
    return Pipeline([("features", features), ("clf", classifier)])


def train() -> dict:
    df = load_training_data()
    train_df, val_df, test_df = split_data(df)
    print(f"rows: train={len(train_df)} val={len(val_df)} test={len(test_df)}  scam share={df['y'].mean():.1%}")

    pipeline = build_pipeline()
    # sample_weight: our own Indian examples count more than the (mostly British) public SMS data
    pipeline.fit(train_df["message"].map(normalize), train_df["y"], clf__sample_weight=train_df["weight"])

    # 1) choose the threshold on VALIDATION data
    val_prob = pipeline.predict_proba(val_df["message"].map(normalize))[:, 1]
    threshold = pick_threshold(val_df["y"], val_prob, sample_weight=val_df["weight"])
    unsure_low = pick_unsure_low(val_df["y"], val_prob, threshold, sample_weight=val_df["weight"])

    # 2) report the honest score on TEST data (never used for any choice)
    test_prob = pipeline.predict_proba(test_df["message"].map(normalize))[:, 1]
    test_pred = (test_prob >= threshold).astype(int)

    print(f"\nthreshold chosen on validation data: {threshold:.3f}")
    print(classification_report(test_df["y"], test_pred, target_names=["safe", "scam"], zero_division=0))

    metrics = {
        "model": "tfidf_logistic_regression",
        "rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "threshold": round(threshold, 4),
        "unsure_low": round(unsure_low, 4),
        "test": binary_report(test_df["y"], test_pred),
    }

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "threshold": threshold, "unsure_low": unsure_low},
        config.BASELINE_PATH,
    )
    (config.REPORTS_DIR / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model to {config.BASELINE_PATH}")
    return metrics


if __name__ == "__main__":
    train()