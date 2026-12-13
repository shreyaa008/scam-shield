import pandas as pd
import pytest

from scamshield import config, data


def test_seed_loads_with_both_classes(seed_df):
    assert len(seed_df) >= 50
    assert set(seed_df["label"]) == {"scam", "safe"}


def test_split_sizes_ratio_and_no_overlap(seed_df):
    train, val, test = data.split_data(seed_df)
    assert len(train) + len(val) + len(test) == len(seed_df)
    assert abs(len(test) / len(seed_df) - 0.2) < 0.03 and abs(len(val) / len(seed_df) - 0.2) < 0.03
    shares = [part["y"].mean() for part in (train, val, test)]
    assert max(shares) - min(shares) < 0.1
    sets = [set(part["message"]) for part in (train, val, test)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_split_is_deterministic(seed_df):
    a = data.split_data(seed_df)[2]["message"].tolist()
    b = data.split_data(seed_df)[2]["message"].tolist()
    assert a == b


def test_split_rejects_too_little_data():
    tiny = pd.DataFrame({"message": list("abcdef"), "y": [0, 0, 0, 1, 1, 1]})
    with pytest.raises(ValueError, match="at least 10"):
        data.split_data(tiny)


@pytest.fixture()
def point_to(monkeypatch):
    def _point(path):
        monkeypatch.setattr(config, "SMS_DATA_FILE", str(path))
    return _point


def test_kaggle_csv_latin1_with_unnamed_columns(tmp_path, point_to):
    f = tmp_path / "spam.csv"
    f.write_bytes("v1,v2,Unnamed: 2\nham,caf\xe9 at 5?,\nspam,WIN a prize now,\nham,ok see you,\n".encode("latin-1"))
    point_to(f)
    df = data.load_sms_collection()
    assert len(df) == 3 and set(df["label"]) == {"safe", "scam"}


def test_kaggle_csv_with_category_message_columns(tmp_path, point_to):
    f = tmp_path / "spam.csv"
    f.write_text("Category,Message\nham,hello there\nspam,free money click now\n", encoding="utf-8")
    point_to(f)
    assert len(data.load_sms_collection()) == 2


def test_uci_tab_separated_format(tmp_path, point_to):
    f = tmp_path / "SMSSpamCollection"
    f.write_text('ham\tI said "hi" to him\nspam\tWINNER!! claim your prize\n', encoding="utf-8")
    point_to(f)
    df = data.load_sms_collection()
    assert len(df) == 2 and df["message"].iloc[0].startswith("I said")


def test_wrong_columns_give_a_clear_error(tmp_path, point_to):
    f = tmp_path / "spam.csv"
    f.write_text("foo,bar\n1,2\n", encoding="utf-8")
    point_to(f)
    with pytest.raises(ValueError, match="Could not find"):
        data.load_sms_collection()


def test_empty_messages_are_dropped(tmp_path, point_to):
    f = tmp_path / "spam.csv"
    f.write_text("v1,v2\nham,\nham,   \nspam,real text\n", encoding="utf-8")
    point_to(f)
    assert len(data.load_sms_collection()) == 1


def test_missing_seed_file_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SEED_CSV", tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError):
        data.load_seed()


def test_training_data_has_weights_and_indian_rows_count_more(monkeypatch):
    monkeypatch.setattr(config, "SMS_DATA_FILE", "")
    df = data.load_training_data()
    assert "weight" in df.columns and (df["weight"] > 0).all()


def test_indian_holdout_exists_and_never_overlaps_training():
    holdout = pd.read_csv(config.HOLDOUT_CSV)
    assert set(holdout["label"]) == {"scam", "safe"} and len(holdout) >= 30
    assert not set(holdout["message"]) & set(data.load_seed()["message"])