from __future__ import annotations
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_cleaning import clean_text

def ensure_vader() -> None:
    """Download VADER lexicon if missing."""
    import nltk
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        nltk.download("vader_lexicon")

def score_sentiment_vader(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    ensure_vader()
    sia = SentimentIntensityAnalyzer()
    out = df.copy()
    out["clean_text"] = out[text_col].map(clean_text)
    out["sentiment_compound"] = out["clean_text"].map(lambda s: sia.polarity_scores(s)["compound"])
    return out

def add_tfidf_features(df: pd.DataFrame, text_col: str = "clean_text", max_features: int = 2000) -> tuple[pd.DataFrame, TfidfVectorizer]:
    """Optional: add sparse TF-IDF features for exploratory modeling."""
    vec = TfidfVectorizer(max_features=max_features, ngram_range=(1,2), stop_words="english")
    X = vec.fit_transform(df[text_col].fillna(""))
    # Keep features separate; do not expand into df by default (would bloat memory)
    return df, vec
