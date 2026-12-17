"""A tiny safety net on top of the classifier.

The classifier learns from examples, so a small training set can miss a textbook scam. Some requests
are never legitimate, whatever the classifier says: asking you to share an OTP, PIN, CVV or password,
or to install a remote-control app. If the classifier says "safe" but one of these is present,
the verdict is raised to "unsure" (never lowered, and never straight to "scam").

A sentence that WARNS ("Do not share this OTP with anyone") is not a request, so sentences
containing a negation are ignored. Known limit: rules only know the patterns written here.
"""
import re

SECRET = r"(?:otp|one[\s-]?time[\s-]?password|pin|cvv|cvc|password|passcode|card\s+number|upi\s*pin)"
ASK = r"(?:share|send|tell|give|provide|forward|reply\s+with|enter|read\s+out|batao|bhejo|bhej\s+do|dena|de\s+do)"
REQUEST_RE = re.compile(rf"\b{ASK}\b[^.!?\n]{{0,60}}\b{SECRET}\b|\b{SECRET}\b[^.!?\n]{{0,40}}\b{ASK}\b", re.IGNORECASE)
REMOTE_APP_RE = re.compile(r"\b(?:anydesk|teamviewer|quicksupport|rustdesk|screen\s*share)\b", re.IGNORECASE)
NEGATION_RE = re.compile(r"\b(?:not|never|don'?t|dont|do\s+not|nobody|no\s+one|mat|nahi|kabhi\s+nahi)\b", re.IGNORECASE)
SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")


def red_flags(text: str) -> list[str]:
    """Return short names of the red flags found in a message (empty list = none)."""
    flags = []
    for sentence in SENTENCE_SPLIT_RE.split(text):
        if NEGATION_RE.search(sentence):
            continue
        if REQUEST_RE.search(sentence) and "asks for OTP/PIN/password" not in flags:
            flags.append("asks for OTP/PIN/password")
        if REMOTE_APP_RE.search(sentence) and "remote-access app" not in flags:
            flags.append("remote-access app")
    return flags
