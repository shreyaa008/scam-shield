"""Stage 2: fine-tune a multilingual BERT for scam / safe classification.

Run (a GPU such as Google Colab is recommended):
    python -m scamshield.text.bert_finetune --model bert-base-multilingual-cased --epochs 3

Other models to try with --model:
    google/muril-base-cased       (built for Indian languages, including Hinglish-like text)
    xlm-roberta-base

Requires: pip install -r requirements-ml.txt

What "fine-tuning" means here: we start from a model that already understands language,
and train it a little more on our labelled scam messages so its final layer predicts
scam / safe. Same split and same threshold method as the baseline, so the comparison is fair.
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import classification_report
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from .. import config
from ..data import load_training_data, split_data
from ..metrics import binary_report, pick_threshold, pick_unsure_low
from .preprocess import normalize


class TextDataset(torch.utils.data.Dataset):
    """Tokenizes all messages once and serves them one by one."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(
            [normalize(t) for t in texts], truncation=True, padding=True, max_length=max_len
        )
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: torch.tensor(values[index]) for key, values in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[index])
        return item


class WeightedTrainer(Trainer):
    """Trainer whose loss counts mistakes on the rarer class (scam) more heavily."""

    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(outputs.logits.device))
        loss = loss_fn(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss


def scam_probabilities(logits: np.ndarray) -> np.ndarray:
    """Softmax over the two logits; return the probability of class 1 (scam)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True))[:, 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-multilingual-cased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-len", type=int, default=128)
    args = parser.parse_args()

    df = load_training_data()
    train_df, val_df, test_df = split_data(df)
    print(f"rows: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "safe", 1: "scam"},
        label2id={"safe": 0, "scam": 1},
    )

    train_ds = TextDataset(train_df["message"], train_df["y"], tokenizer, args.max_len)
    val_ds = TextDataset(val_df["message"], val_df["y"], tokenizer, args.max_len)
    test_ds = TextDataset(test_df["message"], test_df["y"], tokenizer, args.max_len)

    counts = np.bincount(train_df["y"], minlength=2)
    class_weights = torch.tensor(len(train_df) / (2.0 * counts), dtype=torch.float)

    training_args = TrainingArguments(
        output_dir=str(config.BERT_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=32,
        learning_rate=args.lr,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        seed=config.RANDOM_SEED,
        report_to="none",
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        class_weights=class_weights,
    )
    trainer.train()

    # threshold on validation, honest score on test: same method as the baseline
    val_prob = scam_probabilities(trainer.predict(val_ds).predictions)
    threshold = pick_threshold(val_df["y"], val_prob, sample_weight=val_df["weight"])
    unsure_low = pick_unsure_low(val_df["y"], val_prob, threshold, sample_weight=val_df["weight"])
    test_prob = scam_probabilities(trainer.predict(test_ds).predictions)
    test_pred = (test_prob >= threshold).astype(int)

    print(f"\nthreshold chosen on validation data: {threshold:.3f}")
    print(classification_report(test_df["y"], test_pred, target_names=["safe", "scam"], zero_division=0))

    config.BERT_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(config.BERT_DIR))
    tokenizer.save_pretrained(str(config.BERT_DIR))
    (config.BERT_DIR / "threshold.json").write_text(
        json.dumps({"threshold": threshold, "unsure_low": unsure_low, "max_len": args.max_len})
    )
    metrics = {
        "model": args.model,
        "threshold": round(threshold, 4),
        "test": binary_report(test_df["y"], test_pred),
    }
    (config.REPORTS_DIR / "bert_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model to {config.BERT_DIR}")


if __name__ == "__main__":
    main()