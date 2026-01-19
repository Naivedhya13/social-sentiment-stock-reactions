import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")

def clean_text(text: str) -> str:
    """Lightweight cleaning suitable for sentiment scoring."""
    if not isinstance(text, str):
        return ""
    t = text.strip()
    t = URL_RE.sub("", t)
    t = MENTION_RE.sub("", t)
    # keep hashtag words
    t = HASHTAG_RE.sub(r"\1", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()
