"""Stage 5: classic image augmentation (the baseline to beat before trying generative models).

Makes slightly changed copies of the training screenshots: small crops, tiny rotations,
brightness and contrast changes, blur and JPEG compression, like screenshots that went through
WhatsApp. Use it on the TRAIN folder only. Never augment validation or test images, or the
scores become dishonest.

    python -m scamshield.images.augment --input-dir data/images/train/fake \
        --output-dir data/images/train/fake_aug --per-image 5

Then compare: detector trained with the original images, with these augmentations, and (later,
in the generative-models lessons) with synthetic images. Record each result in the decision log.
"""
import argparse
import io
import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def augment_once(image: Image.Image, rng: random.Random) -> Image.Image:
    width, height = image.size
    scale = rng.uniform(0.85, 1.0)
    crop_w, crop_h = int(width * scale), int(height * scale)
    left, top = rng.randint(0, width - crop_w), rng.randint(0, height - crop_h)
    image = image.crop((left, top, left + crop_w, top + crop_h))
    image = image.rotate(rng.uniform(-3, 3), expand=True, fillcolor=(255, 255, 255))
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    buffer = io.BytesIO()  # a JPEG round trip imitates messaging-app compression
    image.save(buffer, format="JPEG", quality=rng.randint(40, 90))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--per-image", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise SystemExit(f"Input folder not found: {input_dir}")
    if args.per_image < 1:
        raise SystemExit("--per-image must be at least 1")

    rng = random.Random(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = skipped = 0
    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        try:
            original = Image.open(path).convert("RGB")
        except Exception as error:  # corrupt or unreadable file: skip it, do not stop the whole run
            print(f"skipping {path.name}: {type(error).__name__}")
            skipped += 1
            continue
        for i in range(args.per_image):
            augment_once(original, rng).save(out / f"{path.stem}_aug{i}.jpg", quality=90)
            count += 1
    if count == 0:
        raise SystemExit(f"No readable images ({', '.join(sorted(EXTENSIONS))}) found in {input_dir}")
    print(f"wrote {count} augmented images to {out}" + (f" ({skipped} files skipped)" if skipped else ""))


if __name__ == "__main__":
    main()
