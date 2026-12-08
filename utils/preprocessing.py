"""
preprocessing.py - Text Cleaning and Normalization Utilities
=============================================================
This module handles all text preprocessing before NLP/ML tasks.
Key operations: lowercasing, removing punctuation, stopword removal,
stemming, and creating combined text features for TF-IDF vectorization.

Why we do this: Machine learning models work on numbers, not raw text.
We must clean and normalize text so that "CAFE", "cafe", and "Café"
are treated as the same word.
"""

import re
import string
import nltk
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ensure required NLTK resources are available (downloaded once per machine)
# ---------------------------------------------------------------------------
def _download_nltk_resources():
    """Download required NLTK corpora if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as e:
                logger.warning(f"Could not download NLTK resource '{name}': {e}")

_download_nltk_resources()

try:
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()

STEMMER = PorterStemmer()
LEMMATIZER = WordNetLemmatizer()

# Extra domain-specific stopwords we want to remove from business text
DOMAIN_STOPWORDS = {
    "place", "good", "great", "nice", "best", "also", "one", "get",
    "go", "come", "visit", "would", "could", "really", "very",
}
ALL_STOPWORDS = STOP_WORDS | DOMAIN_STOPWORDS


def clean_text(text: str, remove_stopwords: bool = True, stem: bool = False,
               lemmatize: bool = True) -> str:
    """
    Clean and normalize a piece of text.

    Steps:
    1. Lowercase
    2. Remove URLs, emails, special characters
    3. Remove extra whitespace
    4. Tokenize
    5. Remove stopwords (optional)
    6. Stem or lemmatize (optional)

    Args:
        text: Raw input text string.
        remove_stopwords: Whether to remove common stopwords.
        stem: Whether to apply Porter Stemming.
        lemmatize: Whether to apply WordNet Lemmatization.

    Returns:
        Cleaned text as a single string.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Step 3: Remove emails
    text = re.sub(r"\S+@\S+", " ", text)

    # Step 4: Remove punctuation and special characters (keep spaces)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # Step 5: Remove digits (optional for business descriptions, keep for prices)
    text = re.sub(r"\d+", " ", text)

    # Step 6: Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Step 7: Tokenize
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()

    # Step 8: Remove stopwords
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ALL_STOPWORDS and len(t) > 2]

    # Step 9: Lemmatize or Stem
    if lemmatize:
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    elif stem:
        tokens = [STEMMER.stem(t) for t in tokens]

    return " ".join(tokens)


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """
    Extract the most meaningful keywords from text.
    Uses simple frequency-based extraction after cleaning.

    Args:
        text: Raw input text.
        top_n: Number of top keywords to return.

    Returns:
        List of keyword strings.
    """
    cleaned = clean_text(text, remove_stopwords=True, lemmatize=True)
    tokens = cleaned.split()
    # Count frequency
    freq: dict = {}
    for token in tokens:
        freq[token] = freq.get(token, 0) + 1
    # Sort by frequency descending
    sorted_keywords = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [kw for kw, _ in sorted_keywords[:top_n]]


def create_business_text_feature(business: dict) -> str:
    """
    Combine multiple business attributes into a single text string
    for TF-IDF vectorization.

    This is a KEY step in content-based filtering:
    we represent each business as a 'document' that describes it.
    The more words two businesses share (after cleaning), the more
    similar they are according to cosine similarity.

    Args:
        business: Dictionary with business attributes.

    Returns:
        Combined feature string.
    """
    parts = []

    # Repeat important fields to give them more weight
    if business.get("category"):
        parts.extend([str(business["category"])] * 3)  # weight x3
    if business.get("name"):
        parts.append(str(business["name"]))
    if business.get("description"):
        parts.append(str(business["description"]))
    if business.get("facilities"):
        facilities_text = str(business["facilities"]).replace(",", " ")
        parts.extend([facilities_text] * 2)  # weight x2
    if business.get("services"):
        services_text = str(business["services"]).replace(",", " ")
        parts.append(services_text)
    if business.get("city"):
        parts.extend([str(business["city"])] * 2)
    if business.get("area"):
        parts.append(str(business["area"]))
    if business.get("price_range"):
        parts.append(str(business["price_range"]))

    combined = " ".join(parts)
    return clean_text(combined, remove_stopwords=True, lemmatize=True)


def normalize_price_range(price_str: str) -> tuple:
    """
    Convert price range string to (min, max) tuple for comparison.

    Args:
        price_str: e.g. "Affordable (₹200-₹500)"

    Returns:
        Tuple of (min_price, max_price) as integers.
    """
    price_map = {
        "budget": (0, 200),
        "affordable": (200, 500),
        "moderate": (500, 1000),
        "premium": (1000, 2000),
        "luxury": (2000, 10000),
    }
    if not price_str:
        return (0, 10000)
    lower = price_str.lower()
    for key, val in price_map.items():
        if key in lower:
            return val
    # Try regex extraction for explicit ranges
    nums = re.findall(r"\d+", price_str)
    if len(nums) >= 2:
        return (int(nums[0]), int(nums[1]))
    elif len(nums) == 1:
        return (0, int(nums[0]))
    return (0, 10000)


def tokenize_facilities(facilities_str: str) -> List[str]:
    """
    Convert comma-separated facilities string to a cleaned list.

    Args:
        facilities_str: e.g. "Wi-Fi, Parking, AC"

    Returns:
        List of lowercase facility strings.
    """
    if not facilities_str or not isinstance(facilities_str, str):
        return []
    return [f.strip().lower() for f in facilities_str.split(",") if f.strip()]


def calculate_text_similarity_score(text1: str, text2: str) -> float:
    """
    Quick estimate of similarity between two short texts
    using Jaccard similarity on token sets.
    Used as a fast fallback when TF-IDF is not built yet.

    Jaccard similarity = |intersection| / |union|

    Args:
        text1, text2: Text strings to compare.

    Returns:
        Float between 0.0 (no overlap) and 1.0 (identical).
    """
    set1 = set(clean_text(text1).split())
    set2 = set(clean_text(text2).split())
    if not set1 and not set2:
        return 0.0
    intersection = set1 & set2
    union = set1 | set2
    return len(intersection) / len(union) if union else 0.0
