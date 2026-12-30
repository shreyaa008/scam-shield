"""Stage 5: fine-tune ViT or Swin to tell fake payment screenshots from genuine ones.

Run (GPU recommended, e.g. Google Colab):
    python -m scamshield.images.train_detector --arch vit
    python -m scamshield.images.train_detector --arch swin --out models/image_swin

Train both and compare them in the decision log: same data, same settings, different model.
Requires: pip install -r requirements-ml.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .. import config
from ..metrics import binary_report, pick_threshold, pick_unsure_low
from .dataset import CLASS_NAMES, FAKE_INDEX, ImageFolderDataset

ARCHITECTURES = {
    "vit": "google/vit-base-patch16-224-in21k",
    "swin": "microsoft/swin-tiny-patch4-window7-224",
}


def fake_probabilities(model, loader, device):
    """Run the model over a loader; return (true_is_fake, probability_of_fake) arrays."""
    model.eval()
    truths, probs = [], []
    with torch.no_grad():
        for pixels, labels in loader:
            logits = model(pixel_values=pixels.to(device)).logits
            probs.extend(torch.softmax(logits, dim=1)[:, FAKE_INDEX].cpu().tolist())
            truths.extend((labels == FAKE_INDEX).int().tolist())
    return np.array(truths), np.array(probs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=ARCHITECTURES, default="vit")
    parser.add_argument(
        "--pretrained", default=None,
        help="checkpoint name on Hugging Face or a local folder (default: the standard one for --arch)",
    )
    parser.add_argument("--data-dir", default=str(config.IMAGES_DIR))
    parser.add_argument("--out", default=str(config.IMAGE_MODEL_DIR))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    torch.manual_seed(config.RANDOM_SEED)

    name = args.pretrained or ARCHITECTURES[args.arch]
    processor = AutoImageProcessor.from_pretrained(name)
    data_dir = Path(args.data_dir)
    train_ds = ImageFolderDataset(data_dir / "train", processor)
    val_ds = ImageFolderDataset(data_dir / "val", processor)
    test_ds = ImageFolderDataset(data_dir / "test", processor)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)

    model = AutoModelForImageClassification.from_pretrained(
        name,
        num_labels=2,
        id2label={i: n for i, n in enumerate(CLASS_NAMES)},
        label2id={n: i for i, n in enumerate(CLASS_NAMES)},
        ignore_mismatched_sizes=True,  # the pretrained head has a different number of classes
    ).to(device)

    # weight the loss so the rarer class is not ignored
    counts = np.bincount(train_ds.labels(), minlength=2)
    weights = torch.tensor(len(train_ds) / (2.0 * counts), dtype=torch.float).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for pixels, labels in train_loader:
            optimizer.zero_grad()
            logits = model(pixel_values=pixels.to(device)).logits
            loss = loss_fn(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        truth, probs = fake_probabilities(model, val_loader, device)
        report = binary_report(truth, (probs >= 0.5).astype(int))
        print(f"epoch {epoch}: train loss {total_loss / len(train_ds):.4f} | "
              f"val fake precision {report['precision']} recall {report['recall']}")

    # threshold on validation data, honest score on test data (same method as the text models)
    val_truth, val_probs = fake_probabilities(model, val_loader, device)
    threshold = pick_threshold(val_truth, val_probs)
    unsure_low = pick_unsure_low(val_truth, val_probs, threshold)
    test_truth, test_probs = fake_probabilities(model, test_loader, device)
    test_report = binary_report(test_truth, (test_probs >= threshold).astype(int))
    print(f"\nthreshold {threshold:.3f}; test report for the 'fake' class: {test_report}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    processor.save_pretrained(out)
    (out / "threshold.json").write_text(json.dumps({"threshold": threshold, "unsure_low": unsure_low}))
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / f"image_{args.arch}_metrics.json").write_text(
        json.dumps({"arch": args.arch, "threshold": round(threshold, 4), "test": test_report}, indent=2)
    )
    print(f"saved model to {out}")


if __name__ == "__main__":
    main()
