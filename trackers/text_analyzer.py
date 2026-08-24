from __future__ import annotations

import re
from datetime import datetime

import pandas as pd

try:
    from .stream_utils import append_rolling_csv
except ImportError:
    from stream_utils import append_rolling_csv

TEXT_COLUMNS = [
    "timestamp", "sentiment_label", "sentiment_score", "detected_emotion",
    "emotion_confidence", "word_count", "lexical_diversity", "caps_ratio",
    "question_count", "exclamation_count", "stress_keyword_score", "burnout_keyword_score",
    "avg_sentence_length"
]

sentiment_model = None


def _get_sentiment_model():
    global sentiment_model
    if sentiment_model is None:
        try:
            from transformers import pipeline
            sentiment_model = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english",
            )
        except Exception:
            sentiment_model = False
    return sentiment_model


EMOTION_TERMS = {
    "Happy": ("happy", "glad", "joy", "proud", "smile"),
    "Calm": ("calm", "peaceful", "relaxed", "fine", "okay"),
    "Sad": ("sad", "lonely", "upset", "cry", "down"),
    "Frustrated": ("frustrat", "annoy", "irritat", "stuck"),
    "Anxious": ("anxious", "worry", "nervous", "panic", "fear"),
    "Overwhelmed": ("overwhelmed", "too much", "can't cope", "assignments"),
    "Excited": ("excited", "thrilled", "celebrat"),
    "Burnt Out": ("burnt out", "burned out", "exhaust", "drained", "sleepy"),
}


def analyze_journal(text: str):
    """Analyze one journal entry and append its behavioral NLP metrics."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    text = text.strip()
    if not text:
        raise ValueError("text must not be empty")
    words = re.findall(r"\b\w+\b", text)
    lowered = text.lower()
    sentences = [sentence for sentence in re.split(r"[.!?]+", text) if sentence.strip()]
    detected = [name for name, terms in EMOTION_TERMS.items() if any(term in lowered for term in terms)] or ["Neutral"]
    negative_terms = ("stress", "stressed", "anxious", "worry", "overwhelmed", "exhausted", "burnout", "tired")
    burnout_terms = ("burnout", "burnt out", "burned out", "exhausted", "drained", "no energy")
    letters = sum(character.isalpha() for character in text)
    score = 0.5
    label = "NEUTRAL"
    model = _get_sentiment_model()
    if model:
        result = model(text)[0]
        label = result["label"]
        score = float(result["score"])
    else:
        negative_hits = sum(term in lowered for term in negative_terms)
        score = round(max(0, min(1, 0.5 - negative_hits * 0.08)), 3)
        label = "NEGATIVE" if negative_hits else "NEUTRAL"
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sentiment_label": label, "sentiment_score": round(score, 4),
        "detected_emotion": ", ".join(detected),
        "emotion_confidence": round(min(0.55 + len(detected) * 0.08 + min(len(text), 500) / 5000, 0.92), 2),
        "word_count": len(words), "lexical_diversity": round(len(set(word.lower() for word in words)) / max(len(words), 1), 3),
        "caps_ratio": round(sum(character.isupper() for character in text) / max(letters, 1), 3),
        "question_count": text.count("?"), "exclamation_count": text.count("!"),
        "stress_keyword_score": round(sum(term in lowered for term in negative_terms) / max(len(negative_terms), 1), 3),
        "burnout_keyword_score": round(sum(term in lowered for term in burnout_terms) / max(len(burnout_terms), 1), 3),
        "avg_sentence_length": round(len(words) / max(len(sentences), 1), 2),
    }
    append_rolling_csv("text_metrics.csv", record, TEXT_COLUMNS)
    return record


analyze_text = analyze_journal

