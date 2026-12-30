# Image data for the payment-screenshot detector (Stage 5)

Put your images in this layout (the folders are ignored by git):

```
data/images/train/fake/       data/images/train/genuine/
data/images/val/fake/         data/images/val/genuine/
data/images/test/fake/        data/images/test/genuine/
```

Rules for this folder:

- Use only screenshots you made yourself or that someone gave you permission to use.
- Hide personal details (names, phone numbers, UPI ids, account numbers, QR codes) before saving.
- Split by **source**, not by file: if one person's screenshot style is in `test`, do not also put it in `train`, or the test score will look better than it is.
- Keep `val` and `test` free of augmented copies. Augment `train` only.
- Keep any image generator inside your own research code. Do not publish a tool that creates fake payment screenshots.
