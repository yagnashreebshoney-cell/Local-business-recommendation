"""
sentiment_analysis.py - Customer Review Sentiment Analysis
===========================================================
Uses VADER (Valence Aware Dictionary and sEntiment Reasoner) to analyze
customer reviews.

WHY VADER?
VADER is specifically designed for social media and short text reviews.
It understands:
  - Capitalization ("GREAT" vs "great")
  - Punctuation ("Great!!!" vs "Great")
  - Negation ("not bad" = somewhat positive)
  - Common slang and emoticons

It outputs a compound score from -1 (most negative) to +1 (most positive).
Mild reviews such as "nothing special" sit just under VADER's default
-0.05 line, so the neutral band is widened slightly:
Threshold: compound >= 0.10 → Positive
           compound <= -0.10 → Negative
           else              → Neutral
"""

import logging
from typing import List, Dict, Optional
from collections import Counter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# VADER setup
# ---------------------------------------------------------------------------
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logger.warning("vaderSentiment not installed. Sentiment analysis will be limited.")

# NLTK for keyword extraction
try:
    import nltk
    from nltk.corpus import stopwords
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()

import re

# ---------------------------------------------------------------------------
# Positive/Negative keyword lists for keyword extraction
# ---------------------------------------------------------------------------
POSITIVE_KEYWORDS = {
    "excellent", "amazing", "wonderful", "fantastic", "great", "awesome",
    "outstanding", "superb", "perfect", "brilliant", "love", "loved",
    "best", "clean", "friendly", "helpful", "quick", "fast", "tasty",
    "delicious", "fresh", "comfortable", "cozy", "pleasant", "affordable",
    "value", "recommended", "professional", "courteous", "spacious",
    "hygienic", "quality", "satisfied", "happy", "good", "nice",
}

NEGATIVE_KEYWORDS = {
    "terrible", "horrible", "awful", "bad", "worst", "poor", "disappointing",
    "slow", "rude", "dirty", "overpriced", "expensive", "noisy", "crowded",
    "unhelpful", "unprofessional", "mediocre", "average", "stale", "cold",
    "wait", "delay", "wrong", "mistake", "unfriendly", "broken", "small",
    "unclean", "unhygienic", "boring", "bland",
}


# ---------------------------------------------------------------------------
# Core sentiment functions
# ---------------------------------------------------------------------------

def analyze_single_review(review_text: str) -> Dict:
    """
    Analyze sentiment of a single review text.

    Args:
        review_text: Raw review string.

    Returns:
        Dictionary with:
            - compound: float (-1 to +1)
            - pos, neg, neu: float (proportions, sum to 1)
            - label: "positive" / "negative" / "neutral"
    """
    if not review_text or not isinstance(review_text, str):
        return {"compound": 0.0, "pos": 0.0, "neg": 0.0, "neu": 1.0, "label": "neutral"}

    if VADER_AVAILABLE:
        scores = _vader.polarity_scores(review_text)
        compound = scores["compound"]
    else:
        # Simple fallback: count positive/negative words
        words = set(review_text.lower().split())
        pos_count = len(words & POSITIVE_KEYWORDS)
        neg_count = len(words & NEGATIVE_KEYWORDS)
        total = pos_count + neg_count
        if total == 0:
            compound = 0.0
        else:
            compound = (pos_count - neg_count) / total
        scores = {
            "compound": compound,
            "pos": pos_count / max(total, 1),
            "neg": neg_count / max(total, 1),
            "neu": 1.0 - abs(compound),
        }

    # Slightly wider than VADER's ±0.05 so lukewarm lines
    # ("okay", "nothing special") stay neutral instead of negative.
    if compound >= 0.10:
        label = "positive"
    elif compound <= -0.10:
        label = "negative"
    else:
        label = "neutral"

    return {
        "compound": round(compound, 4),
        "pos": round(scores.get("pos", 0.0), 4),
        "neg": round(scores.get("neg", 0.0), 4),
        "neu": round(scores.get("neu", 1.0), 4),
        "label": label,
    }


def analyze_business_reviews(reviews: List[Dict]) -> Dict:
    """
    Aggregate sentiment analysis for all reviews of a business.

    Args:
        reviews: List of review dicts, each with a 'review_text' key.

    Returns:
        Aggregated sentiment summary dict with:
            - overall_sentiment_score: float (-1 to +1)
            - positive_percent: float
            - negative_percent: float
            - neutral_percent: float
            - positive_keywords: list of common positive words
            - negative_keywords: list of common negative words
            - total_reviews: int
            - sentiment_distribution: dict
            - summary: str (human-readable summary)
    """
    if not reviews:
        return _empty_sentiment_result()

    individual_results = []
    all_text = []

    for review in reviews:
        text = review.get("review_text", "") or review.get("text", "") or ""
        if text:
            result = analyze_single_review(text)
            individual_results.append(result)
            all_text.append(text.lower())

    if not individual_results:
        return _empty_sentiment_result()

    total = len(individual_results)
    positive_count = sum(1 for r in individual_results if r["label"] == "positive")
    negative_count = sum(1 for r in individual_results if r["label"] == "negative")
    neutral_count = sum(1 for r in individual_results if r["label"] == "neutral")

    positive_pct = round((positive_count / total) * 100, 1)
    negative_pct = round((negative_count / total) * 100, 1)
    neutral_pct = round((neutral_count / total) * 100, 1)

    avg_compound = sum(r["compound"] for r in individual_results) / total

    # Extract keywords from all reviews
    combined_text = " ".join(all_text)
    pos_kws = _extract_sentiment_keywords(combined_text, "positive")
    neg_kws = _extract_sentiment_keywords(combined_text, "negative")

    # Generate a human-readable summary
    summary = _generate_sentiment_summary(positive_pct, negative_pct, neutral_pct,
                                           avg_compound, total)

    return {
        "overall_sentiment_score": round(avg_compound, 4),
        "positive_percent": positive_pct,
        "negative_percent": negative_pct,
        "neutral_percent": neutral_pct,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "total_reviews": total,
        "positive_keywords": pos_kws,
        "negative_keywords": neg_kws,
        "sentiment_distribution": {
            "Positive": positive_count,
            "Neutral": neutral_count,
            "Negative": negative_count,
        },
        "summary": summary,
        "individual_results": individual_results,
    }


def _empty_sentiment_result() -> Dict:
    """Return a default result when no reviews exist."""
    return {
        "overall_sentiment_score": 0.0,
        "positive_percent": 0.0,
        "negative_percent": 0.0,
        "neutral_percent": 0.0,
        "positive_count": 0,
        "negative_count": 0,
        "neutral_count": 0,
        "total_reviews": 0,
        "positive_keywords": [],
        "negative_keywords": [],
        "sentiment_distribution": {"Positive": 0, "Neutral": 0, "Negative": 0},
        "summary": "No reviews available yet.",
        "individual_results": [],
    }


def _extract_sentiment_keywords(text: str, sentiment_type: str, top_n: int = 5) -> List[str]:
    """
    Extract the most common positive or negative keywords from text.

    Args:
        text: Combined review text (lowercase).
        sentiment_type: "positive" or "negative".
        top_n: Number of keywords to return.

    Returns:
        List of top keyword strings.
    """
    keyword_set = POSITIVE_KEYWORDS if sentiment_type == "positive" else NEGATIVE_KEYWORDS
    words = re.findall(r"\b[a-z]{3,}\b", text)
    matched = [w for w in words if w in keyword_set]
    counter = Counter(matched)
    return [kw for kw, _ in counter.most_common(top_n)]


def _generate_sentiment_summary(pos_pct: float, neg_pct: float, neu_pct: float,
                                 compound: float, total: int) -> str:
    """
    Generate a human-readable sentiment summary string.
    """
    if total == 0:
        return "No reviews available."

    if pos_pct >= 70:
        sentiment_str = "overwhelmingly positive"
    elif pos_pct >= 50:
        sentiment_str = "mostly positive"
    elif neg_pct >= 50:
        sentiment_str = "mostly negative"
    elif neg_pct >= 30:
        sentiment_str = "mixed with notable negatives"
    else:
        sentiment_str = "mixed"

    return (
        f"Based on {total} review{'s' if total != 1 else ''}, customer sentiment is "
        f"{sentiment_str}. {pos_pct}% positive, {neu_pct}% neutral, {neg_pct}% negative."
    )


def get_sentiment_label_color(label: str) -> str:
    """Return a color hex code for a sentiment label (for UI display)."""
    return {
        "positive": "#2ecc71",
        "negative": "#e74c3c",
        "neutral": "#f39c12",
    }.get(label.lower(), "#95a5a6")


def batch_analyze_and_update(session, BusinessModel, ReviewModel) -> int:
    """
    Re-analyze all reviews in the database that don't have sentiment scores.
    Called during database seeding or admin requests.

    Args:
        session: SQLAlchemy database session.
        BusinessModel: The Business ORM model class.
        ReviewModel: The Review ORM model class.

    Returns:
        Number of reviews updated.
    """
    updated = 0
    try:
        reviews_without_sentiment = session.query(ReviewModel).filter(
            (ReviewModel.sentiment_label == None) |  # noqa: E711
            (ReviewModel.sentiment_label == "")
        ).all()

        for review in reviews_without_sentiment:
            if review.review_text:
                result = analyze_single_review(review.review_text)
                review.sentiment_label = result["label"]
                review.sentiment_score = result["compound"]
                updated += 1

        session.commit()
        logger.info(f"Updated sentiment for {updated} reviews.")
    except Exception as e:
        session.rollback()
        logger.error(f"Error during batch sentiment analysis: {e}")

    return updated
