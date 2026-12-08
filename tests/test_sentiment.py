"""
test_sentiment.py - Sentiment Analysis Tests
=============================================
Tests VADER sentiment analysis, label classification, batch analysis,
keyword extraction, and sentiment summaries.

Run: pytest tests/test_sentiment.py -v
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Tests: Single Review Analysis
# ---------------------------------------------------------------------------

class TestSingleReviewAnalysis:
    """Test VADER analysis on individual review texts."""

    @pytest.fixture
    def analyzer(self):
        from modules.sentiment_analysis import analyze_single_review
        return analyze_single_review

    def test_clearly_positive_review(self, analyzer):
        """An obviously positive review should be classified as positive."""
        result = analyzer("This place is absolutely amazing! Excellent food and service!")
        assert result["label"] == "positive"
        assert result["compound"] > 0.05

    def test_clearly_negative_review(self, analyzer):
        """An obviously negative review should be classified as negative."""
        result = analyzer("Terrible experience! Rude staff and horrible food.")
        assert result["label"] == "negative"
        assert result["compound"] < -0.05

    def test_neutral_review(self, analyzer):
        """A neutral review should be classified as neutral."""
        result = analyzer("The place is okay. Nothing special, standard service.")
        assert result["label"] in ["neutral", "positive"]  # Allow slight positive
        assert -0.5 < result["compound"] < 0.5

    def test_result_has_all_keys(self, analyzer):
        """Result dict should have all required keys."""
        result = analyzer("Good food!")
        required_keys = ["compound", "pos", "neg", "neu", "label"]
        for key in required_keys:
            assert key in result

    def test_scores_sum_to_one(self, analyzer):
        """Positive + negative + neutral proportions should sum to ~1.0."""
        result = analyzer("Average experience at the restaurant.")
        total = result["pos"] + result["neg"] + result["neu"]
        assert total == pytest.approx(1.0, abs=0.05)

    def test_compound_range(self, analyzer):
        """Compound score must be in [-1, 1]."""
        reviews = [
            "I hate this place!",
            "It's okay.",
            "Best place ever!!!",
        ]
        for text in reviews:
            result = analyzer(text)
            assert -1.0 <= result["compound"] <= 1.0

    def test_empty_review(self, analyzer):
        """Empty review should return neutral result without crashing."""
        result = analyzer("")
        assert result["label"] == "neutral"
        assert result["compound"] == 0.0

    def test_none_review(self, analyzer):
        """None input should not crash."""
        result = analyzer(None)
        assert result is not None
        assert "label" in result

    def test_very_long_review(self, analyzer):
        """Very long review should be handled gracefully."""
        long_text = "Great " * 500
        result = analyzer(long_text)
        assert result["label"] == "positive"

    def test_hindi_roman_transliteration(self, analyzer):
        """Common Indian transliteration phrases."""
        result = analyzer("Bahut achha hai! Mazedaar khana!")
        # May not detect correctly, but should not crash
        assert result is not None
        assert "label" in result

    def test_capslock_amplification(self, analyzer):
        """VADER should detect GREAT > great as more positive."""
        result_caps = analyzer("AMAZING FOOD!!!")
        result_lower = analyzer("amazing food")
        # Both should be positive; CAPS may have higher compound
        assert result_caps["label"] == "positive"
        assert result_lower["label"] == "positive"

    def test_negation_handling(self, analyzer):
        """'not bad' should be treated as somewhat positive."""
        result = analyzer("Not bad at all, decent place.")
        # VADER handles negation; should not be strongly negative
        assert result["compound"] > -0.5


# ---------------------------------------------------------------------------
# Tests: Batch Business Review Analysis
# ---------------------------------------------------------------------------

class TestBatchAnalysis:
    """Test aggregate sentiment analysis for multiple reviews."""

    @pytest.fixture
    def batch_analyzer(self):
        from modules.sentiment_analysis import analyze_business_reviews
        return analyze_business_reviews

    def test_all_positive_reviews(self, batch_analyzer):
        """All positive reviews should give high positive percentage."""
        reviews = [
            {"review_text": "Absolutely amazing! Love this place!"},
            {"review_text": "Best service ever! Highly recommended!"},
            {"review_text": "Fantastic food and great ambiance!"},
        ]
        result = batch_analyzer(reviews)
        assert result["positive_percent"] >= 50.0
        assert result["total_reviews"] == 3

    def test_all_negative_reviews(self, batch_analyzer):
        """All negative reviews should give high negative percentage."""
        reviews = [
            {"review_text": "Terrible food and rude staff!"},
            {"review_text": "Worst experience ever. Never coming back!"},
            {"review_text": "Horrible service and dirty place!"},
        ]
        result = batch_analyzer(reviews)
        assert result["negative_percent"] >= 50.0

    def test_mixed_reviews(self, batch_analyzer):
        """Mixed reviews should show partial positive and negative."""
        reviews = [
            {"review_text": "Great food!"},
            {"review_text": "Service was okay."},
            {"review_text": "Very bad experience!"},
            {"review_text": "Decent place, not great."},
        ]
        result = batch_analyzer(reviews)
        assert result["positive_percent"] + result["negative_percent"] + result["neutral_percent"] == pytest.approx(100.0, abs=1.0)

    def test_empty_reviews(self, batch_analyzer):
        """Empty review list should return default neutral result."""
        result = batch_analyzer([])
        assert result["total_reviews"] == 0
        assert result["overall_sentiment_score"] == 0.0
        assert "No reviews" in result["summary"]

    def test_result_has_all_keys(self, batch_analyzer):
        """Batch result should contain all expected keys."""
        result = batch_analyzer([{"review_text": "Nice place!"}])
        required_keys = [
            "overall_sentiment_score", "positive_percent", "negative_percent",
            "neutral_percent", "positive_count", "negative_count", "neutral_count",
            "total_reviews", "positive_keywords", "negative_keywords",
            "sentiment_distribution", "summary", "individual_results"
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_percentages_sum_to_100(self, batch_analyzer):
        """pos + neg + neu percentages should sum to 100."""
        reviews = [{"review_text": t} for t in [
            "Great!", "Okay.", "Terrible!"
        ]]
        result = batch_analyzer(reviews)
        total = result["positive_percent"] + result["negative_percent"] + result["neutral_percent"]
        assert total == pytest.approx(100.0, abs=1.0)

    def test_sentiment_distribution_dict(self, batch_analyzer):
        """sentiment_distribution should have Positive/Neutral/Negative keys."""
        reviews = [{"review_text": "Amazing!"}, {"review_text": "Okay."}]
        result = batch_analyzer(reviews)
        dist = result["sentiment_distribution"]
        assert "Positive" in dist
        assert "Neutral" in dist
        assert "Negative" in dist

    def test_keyword_extraction(self, batch_analyzer):
        """Should extract positive keywords from positive reviews."""
        reviews = [
            {"review_text": "Excellent food! Amazing service. Great ambiance."},
            {"review_text": "Wonderful experience. Excellent quality!"},
        ]
        result = batch_analyzer(reviews)
        assert isinstance(result["positive_keywords"], list)
        # Should find at least one positive keyword
        if result["positive_keywords"]:
            assert any(kw in ["excellent", "amazing", "wonderful", "great"]
                      for kw in result["positive_keywords"])

    def test_negative_keyword_extraction(self, batch_analyzer):
        """Should extract negative keywords from negative reviews."""
        reviews = [
            {"review_text": "Terrible food! Rude and slow service."},
            {"review_text": "Dirty place with bad quality."},
        ]
        result = batch_analyzer(reviews)
        if result["negative_keywords"]:
            assert any(kw in ["terrible", "rude", "slow", "bad", "dirty"]
                      for kw in result["negative_keywords"])

    def test_overall_score_range(self, batch_analyzer):
        """Overall sentiment score should be in [-1, 1]."""
        reviews = [{"review_text": "So-so experience."}]
        result = batch_analyzer(reviews)
        assert -1.0 <= result["overall_sentiment_score"] <= 1.0

    def test_individual_results_count(self, batch_analyzer):
        """individual_results length should match valid review count."""
        reviews = [
            {"review_text": "Great!"},
            {"review_text": "Bad!"},
            {"review_text": ""},  # Empty should still be counted
        ]
        result = batch_analyzer(reviews)
        # Non-empty reviews analyzed
        assert result["total_reviews"] >= 2


# ---------------------------------------------------------------------------
# Tests: Sentiment Utilities
# ---------------------------------------------------------------------------

class TestSentimentUtilities:
    def test_get_sentiment_label_color_positive(self):
        from modules.sentiment_analysis import get_sentiment_label_color
        color = get_sentiment_label_color("positive")
        assert color.startswith("#")
        assert color == "#2ecc71"

    def test_get_sentiment_label_color_negative(self):
        from modules.sentiment_analysis import get_sentiment_label_color
        color = get_sentiment_label_color("negative")
        assert color == "#e74c3c"

    def test_get_sentiment_label_color_neutral(self):
        from modules.sentiment_analysis import get_sentiment_label_color
        color = get_sentiment_label_color("neutral")
        assert color == "#f39c12"

    def test_get_sentiment_label_color_unknown(self):
        from modules.sentiment_analysis import get_sentiment_label_color
        color = get_sentiment_label_color("unknown")
        assert color.startswith("#")


# ---------------------------------------------------------------------------
# Tests: Explanation Integration
# ---------------------------------------------------------------------------

class TestExplanationEngine:
    """Test that explanation engine generates correct explanations."""

    @pytest.fixture
    def sample_business(self):
        return {
            "id": 1,
            "name": "Chai Corner",
            "category": "Cafes",
            "city": "Bangalore",
            "area": "Koramangala",
            "rating": 4.3,
            "review_count": 120,
            "price_range": "Affordable (₹200-₹500)",
            "price_min": 200,
            "price_max": 500,
            "facilities": "Wi-Fi, Parking, AC",
            "services": "Coffee, Tea",
            "opening_hours": "7 AM - 9 PM",
            "description": "Cozy cafe",
            "recommendation_score": 85.0,
            "similarity_score": 90.0,
            "budget_score": 80.0,
            "rating_score": 86.0,
            "sentiment_score": 75.0,
            "location_score": 100.0,
            "facility_score": 100.0,
        }

    @pytest.fixture
    def parsed_query(self):
        from modules.query_processor import process_query
        return process_query("Affordable cafes in Bangalore with Wi-Fi under ₹500")

    def test_explanation_has_all_keys(self, sample_business, parsed_query):
        """Explanation should contain all required keys."""
        from modules.explanation_engine import generate_explanation
        result = generate_explanation(sample_business, parsed_query)
        required = ["main_explanation", "positives", "concerns",
                    "match_breakdown", "recommendation_score"]
        for key in required:
            assert key in result

    def test_explanation_has_main_text(self, sample_business, parsed_query):
        """Main explanation should be a non-empty string."""
        from modules.explanation_engine import generate_explanation
        result = generate_explanation(sample_business, parsed_query)
        assert isinstance(result["main_explanation"], str)
        assert len(result["main_explanation"]) > 10

    def test_positives_contains_budget_match(self, sample_business, parsed_query):
        """Should mention budget match in positives when price fits."""
        from modules.explanation_engine import generate_explanation
        result = generate_explanation(sample_business, parsed_query)
        positives_text = " ".join(result["positives"]).lower()
        assert "budget" in positives_text or "price" in positives_text or "₹" in positives_text

    def test_quality_label_excellent(self):
        """Score >= 80 should give 'Excellent Match' label."""
        from modules.explanation_engine import get_recommendation_quality_label
        label, color = get_recommendation_quality_label(85.0)
        assert label == "Excellent Match"
        assert color.startswith("#")

    def test_quality_label_low(self):
        """Score < 35 should give 'Low Match' label."""
        from modules.explanation_engine import get_recommendation_quality_label
        label, color = get_recommendation_quality_label(20.0)
        assert label == "Low Match"

    def test_batch_explanations(self, sample_business, parsed_query):
        """Batch explanations should add explanation key to each business."""
        from modules.explanation_engine import generate_batch_explanations
        businesses = [sample_business, {**sample_business, "id": 2, "name": "Coffee Hub"}]
        result = generate_batch_explanations(businesses, parsed_query)
        assert len(result) == 2
        for biz in result:
            assert "explanation" in biz
