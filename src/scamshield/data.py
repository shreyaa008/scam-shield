"""Loading and splitting the text dataset.

Two sources are combined:
  1. The public "SMS Spam Collection" (about 5,500 English messages). Two formats are accepted:
       - Kaggle:  save the file as data/raw/spam.csv   (columns v1 = label, v2 = message)
       - UCI:     data/raw/SMSSpamCollection           (python scripts/download_uci.py)
     Both are the same messages, so use whichever you have. Only one is read.
  2. data/seed/scam_seed.csv: a small hand-written set of Indian-style scam and safe
     messages (English, Hinglish, a little Punjabi in Roman script). Replace and grow it:
     the seed set is only big enough to make the project run end to end.

Labels inside the project are "scam" and "safe" (the SMS dataset calls them "spam" and "ham").
The column "y" is 1 for scam and 0 for safe.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


COLUMNS = ["label", "lang", "scam_type", "message"]
# Column names used by the different Kaggle uploads of this dataset (compared in lower case).
LABEL_COLUMNS = ("v1", "category", "label", "class", "type")
TEXT_COLUMNS = ("v2", "message", "text", "sms", "content")


def _read_kaggle_csv(path) -> pd.DataFrame:
    """Kaggle spam.csv: usually columns v1 (label) and v2 (message) plus empty 'Unnamed' columns,
    saved in latin-1 (Windows) encoding. Some uploads use the names Category / Message instead."""
    # latin-1 can read any byte, so it is the safe fallback when utf-8 fails.
    try:
        raw = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="latin-1")

    by_lower_name = {str(column).strip().lower(): column for column in raw.columns}
    label_column = next((by_lower_name[n] for n in LABEL_COLUMNS if n in by_lower_name), None)
    text_column = next((by_lower_name[n] for n in TEXT_COLUMNS if n in by_lower_name), None)
    if label_column is None or text_column is None:
        raise ValueError(
            f"Could not find the label and message columns in {path}. Columns found: {list(raw.columns)}"
        )
    return raw[[label_column, text_column]].rename(columns={label_column: "label", text_column: "message"})


def _read_uci_tsv(path) -> pd.DataFrame:
    """UCI SMSSpamCollection: tab-separated, no header line."""
    return pd.read_csv(
        path,
        sep="\t",
        names=["label", "message"],
        quoting=3,  # csv.QUOTE_NONE: messages contain quote characters
        encoding="utf-8",
        encoding_errors="replace",
    )


def _find_sms_file():
    """Return the SMS dataset file to use, or None. Order: SMS_DATA_FILE, Kaggle, UCI."""
    if config.SMS_DATA_FILE:
        return Path(config.SMS_DATA_FILE)
    for candidate in (config.KAGGLE_FILE, config.UCI_FILE):
        if candidate.exists():
            return candidate
    return None


def load_sms_collection() -> pd.DataFrame:
    """The public SMS Spam Collection (Kaggle or UCI format), mapped to our labels.
    Returns an empty table when no file is found."""
    path = _find_sms_file()
    if path is None:
        return pd.DataFrame(columns=COLUMNS)
    if not path.exists():
        raise FileNotFoundError(f"SMS_DATA_FILE points to a file that does not exist: {path}")

    # .csv files are treated as the Kaggle format, anything else as the UCI tab-separated format
    try:
        df = _read_kaggle_csv(path) if path.suffix.lower() == ".csv" else _read_uci_tsv(path)
    except ValueError:
        raise  # already has a clear message
    except Exception as error:  # empty file, broken quoting, wrong format, ...
        raise ValueError(f"Could not read the SMS dataset at {path} ({error}). Check that it is the right file.") from error

    # Drop rows with a missing label or message BEFORE converting to text: older pandas versions
    # turn a missing value into the word "nan", which would then look like a real message.
    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower().map({"spam": "scam", "ham": "safe"})
    df["message"] = df["message"].astype(str).str.strip()
    df = df.dropna(subset=["label"])
    df = df[~df["message"].str.lower().isin(["", "nan"])]
    if df.empty:
        raise ValueError(f"No usable rows in {path}: labels must be 'spam' or 'ham' and messages must not be empty.")
    df["lang"] = "en"
    df["scam_type"] = ""
    print(f"loaded {len(df)} SMS messages from {path}")
    return df[COLUMNS]


def load_seed() -> pd.DataFrame:
    """Our own hand-written Indian-style examples."""
    if not config.SEED_CSV.exists():
        raise FileNotFoundError(f"Seed data not found at {config.SEED_CSV}")
    return pd.read_csv(config.SEED_CSV)


def load_training_data(include_sms: bool = True, include_seed: bool = True) -> pd.DataFrame:
    parts = []
    if include_sms:
        sms = load_sms_collection()
        if len(sms):
            parts.append(sms.assign(weight=1.0))
    if include_seed:
        parts.append(load_seed().assign(weight=config.SEED_WEIGHT))
    if not parts:
        raise ValueError("No data found. Check data/seed/scam_seed.csv, or put spam.csv in data/raw/")

    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    df["y"] = (df["label"] == "scam").astype(int)
    return df


def split_data(df: pd.DataFrame, seed: int = config.RANDOM_SEED):
    """60% train, 20% validation, 20% test, keeping the scam/safe ratio in each part.

    - train: the model learns from this
    - validation: we choose the decision threshold here
    - test: touched only for the final honest score
    """
    counts = df["y"].value_counts()
    if len(counts) < 2 or counts.min() < 10:
        raise ValueError(
            f"Need at least 10 scam and 10 safe messages to split the data, but found {counts.to_dict()} "
            "(1 = scam, 0 = safe). Add more examples to data/seed/scam_seed.csv."
        )
    train_val, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=train_val["y"], random_state=seed
    )  # 0.25 of 80% = 20% of the total
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)