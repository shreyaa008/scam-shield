"""Text cleaning and privacy masking.

Two different jobs:
  - normalize(): makes text easier for models (lowercase, URLs/numbers replaced by
    placeholder words so "http://abc.example" and "http://xyz.example" look the same).
  - mask_pii(): hides phone numbers and long numbers (account / card numbers) before
    anything is logged or sent to an outside LLM.
"""
import re

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Indian mobile numbers: 10 digits starting 6-9, optional +91 / 91 prefix.
# (Numbers written with spaces inside, like "98765 43210", are not caught: a known limit.)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s\-]?)?[6-9]\d{9}(?!\d)")
# Anything else that is 9-18 digits: bank account, card, Aadhaar-like numbers.
LONG_NUMBER_RE = re.compile(r"(?<!\d)\d{9,18}(?!\d)")
SPACES_RE = re.compile(r"\s+")


def mask_pii(text: str) -> str:
    """Replace phone numbers and long numbers with readable placeholders."""
    text = PHONE_RE.sub("[PHONE]", text)
    text = LONG_NUMBER_RE.sub("[NUMBER]", text)
    return text


def normalize(text: str) -> str:
    """Lowercase, replace URLs and numbers by placeholder words, collapse spaces.

    The function is idempotent: normalize(normalize(x)) == normalize(x).
    """
    text = URL_RE.sub(" urltoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = LONG_NUMBER_RE.sub(" numbertoken ", text)
    text = text.lower()
    return SPACES_RE.sub(" ", text).strip()
