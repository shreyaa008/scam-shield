"""Stage 7 (and every stage before it): evaluate a text classifier on the held-out test split.

    python -m scamshield.eval.eval_text --model baseline
    python -m scamshield.eval.eval_text --model bert

Reports two views of the same model:
  - strict:   only the "scam" verdict counts as flagged
  - cautious: "scam" and "unsure" both count as flagged (what the app tells users to be careful about)

Also prints the missed scams and the false alarms: reading your model's mistakes is the most
useful thing you can do, and it is where your interview failure cases come from.
"""
import argparse
import json

import pandas as pd

from .. import config
from ..data import load_training_data, split_data
from ..metrics import binary_report
from ..text.classifier import load_classifier


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.TEXT_MODEL, choices=["baseline", "bert"])
    parser.add_argument("--show", type=int, default=10, help="how many mistakes to print")
    args = parser.parse_args()

    _, _, test_df = split_data(load_training_data())
    classifier = load_classifier(args.model)
    predictions = [classifier.predict(message) for message in test_df["message"]]
    verdicts = [p["verdict"] for p in predictions]

    strict = [int(v == "scam") for v in verdicts]
    cautious = [int(v in ("scam", "unsure")) for v in verdicts]
    report = {
        "model": args.model,
        "test_rows": len(test_df),
        "strict": binary_report(test_df["y"], strict),
        "cautious": binary_report(test_df["y"], cautious),
    }
    print(json.dumps(report, indent=2))

    test_df = test_df.assign(verdict=verdicts, probability=[p["scam_probability"] for p in predictions])
    missed = test_df[(test_df["y"] == 1) & (test_df["verdict"] != "scam")]
    false_alarms = test_df[(test_df["y"] == 0) & (test_df["verdict"] == "scam")]
    print(f"\nMissed scams (strict): {len(missed)}")
    for _, row in missed.head(args.show).iterrows():
        print(f"  [{row['probability']:.2f} {row['verdict']}] {row['message'][:110]}")
    print(f"\nFalse alarms: {len(false_alarms)}")
    for _, row in false_alarms.head(args.show).iterrows():
        print(f"  [{row['probability']:.2f}] {row['message'][:110]}")

    # The Indian holdout: realistic Indian messages that were never used for training or choices.
    if config.HOLDOUT_CSV.exists():
        hold = pd.read_csv(config.HOLDOUT_CSV)
        hold["y"] = (hold["label"] == "scam").astype(int)
        hp = [classifier.predict(m) for m in hold["message"]]
        hold = hold.assign(verdict=[p["verdict"] for p in hp], probability=[p["scam_probability"] for p in hp])
        wrong_safe = hold[(hold["y"] == 0) & (hold["verdict"] == "scam")]
        wrong_unsure = hold[(hold["y"] == 0) & (hold["verdict"] == "unsure")]
        missed_scam = hold[(hold["y"] == 1) & (hold["verdict"] == "safe")]
        print(f"\nIndian holdout ({len(hold)} messages, {int(hold['y'].sum())} scams): "
              f"genuine flagged as scam {len(wrong_safe)}, genuine marked unsure {len(wrong_unsure)}, "
              f"scams marked safe {len(missed_scam)}")
        for name, frame in (("GENUINE called scam", wrong_safe), ("SCAM called safe", missed_scam)):
            for _, row in frame.iterrows():
                print(f"  {name} [{row['probability']:.2f}] {row['message'][:100]}")
        report["indian_holdout"] = {
            "rows": len(hold),
            "genuine_called_scam": len(wrong_safe),
            "genuine_called_unsure": len(wrong_unsure),
            "scam_called_safe": len(missed_scam),
        }

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / f"eval_text_{args.model}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()