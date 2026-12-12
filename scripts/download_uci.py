"""Download the UCI SMS Spam Collection into data/raw/SMSSpamCollection.

Run from the project root:   python scripts/download_uci.py

If the download is blocked on your network, do it by hand:
  1. Open https://archive.ics.uci.edu/dataset/228/sms+spam+collection in a browser
  2. Download the zip and unzip it
  3. Put the file named SMSSpamCollection into data/raw/
"""
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
TARGET_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
MANUAL_STEPS = (
    "Download it by hand instead:\n"
    "  1. Open https://archive.ics.uci.edu/dataset/228/sms+spam+collection in a browser\n"
    "  2. Download the zip and unzip it\n"
    f"  3. Put the file named SMSSpamCollection into {TARGET_DIR}"
)


def main() -> int:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            archive.extract("SMSSpamCollection", TARGET_DIR)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(f"\nCould not download the dataset: {error}\n\n{MANUAL_STEPS}")
        return 1
    except (zipfile.BadZipFile, KeyError) as error:
        print(f"\nThe downloaded file was not the expected zip ({error!r}).\n\n{MANUAL_STEPS}")
        return 1
    print(f"Saved to {TARGET_DIR / 'SMSSpamCollection'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
