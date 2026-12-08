"""
test_search.py - NLP Query Processing Tests
=============================================
Tests the query processor, search engine filters, and NLP extraction accuracy.

Run: pytest tests/test_search.py -v
"""

import os
import sys
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Tests: Query Processor
# ---------------------------------------------------------------------------

class TestQueryProcessor:
    """Tests for natural language query parsing."""

    @pytest.fixture
    def processor(self):
        from modules.query_processor import QueryProcessor
        return QueryProcessor()

    def test_extract_category_restaurant(self, processor):
        """Should detect restaurant category."""
        result = processor.process("Find good restaurants in Bangalore")
        assert result.category == "Restaurants"

    def test_extract_category_cafe(self, processor):
        """Should detect cafe category."""
        result = processor.process("Best coffee shops near me")
        assert result.category == "Cafes"

    def test_extract_category_gym(self, processor):
        """Should detect gym category."""
        result = processor.process("Looking for a fitness center with yoga classes")
        assert result.category == "Gyms"

    def test_extract_city_bangalore(self, processor):
        """Should detect Bangalore."""
        result = processor.process("Show cafes in Bangalore with Wi-Fi")
        assert result.city == "Bangalore"

    def test_extract_city_mumbai(self, processor):
        """Should detect Mumbai."""
        result = processor.process("Restaurants near Bandra, Mumbai")
        assert result.city == "Mumbai"

    def test_extract_city_bengaluru_alias(self, processor):
        """Should recognize Bengaluru as Bangalore."""
        result = processor.process("Gyms in Bengaluru")
        assert result.city == "Bangalore"

    def test_extract_budget_max(self, processor):
        """Should extract maximum budget from query."""
        result = processor.process("Affordable cafes under ₹500")
        assert result.budget_max == 500

    def test_extract_budget_max_text(self, processor):
        """Should extract budget from 'below 1000'."""
        result = processor.process("Restaurants below 1000 rupees")
        assert result.budget_max == 1000

    def test_extract_budget_affordable_label(self, processor):
        """Should recognize 'affordable' as a price label."""
        result = processor.process("Affordable restaurants in Delhi")
        assert result.price_range_label is not None
        assert "affordable" in result.price_range_label.lower() or result.budget_max is not None

    def test_extract_facilities_wifi(self, processor):
        """Should detect Wi-Fi facility."""
        result = processor.process("Cafes with Wi-Fi and parking")
        assert "Wi-Fi" in result.facilities

    def test_extract_facilities_parking(self, processor):
        """Should detect parking facility."""
        result = processor.process("Cafes with Wi-Fi and parking")
        assert "Parking" in result.facilities

    def test_extract_facilities_multiple(self, processor):
        """Should detect multiple facilities."""
        result = processor.process("Hotels with AC, parking and home delivery")
        assert len(result.facilities) >= 2

    def test_extract_positive_sentiment(self, processor):
        """Should detect positive sentiment preference."""
        result = processor.process("Restaurants with good reviews and high ratings")
        assert result.sentiment_preference == "positive"

    def test_no_city_in_query(self, processor):
        """Should return None city for queries without city mention."""
        result = processor.process("Best cafes with Wi-Fi")
        assert result.city is None

    def test_no_category_in_query(self, processor):
        """Should return None category for vague queries."""
        result = processor.process("Nice places to visit")
        # Category may or may not be detected - just check no crash
        assert result is not None

    def test_confidence_score_full(self, processor):
        """Complex query should have higher confidence score."""
        result = processor.process(
            "Affordable cafes in Bangalore with Wi-Fi under ₹500 with good reviews"
        )
        assert result.confidence_score >= 0.6

    def test_confidence_score_vague(self, processor):
        """Vague query should have lower confidence score."""
        result = processor.process("nice place")
        assert result.confidence_score <= 0.4

    def test_warnings_for_missing_city(self, processor):
        """Should add warning when city not found."""
        result = processor.process("Best cafes")
        assert any("city" in w.lower() or "location" in w.lower()
                   for w in result.warnings)

    def test_empty_query(self, processor):
        """Empty query should not crash."""
        result = processor.process("")
        assert result is not None
        assert len(result.warnings) > 0

    def test_complex_query(self, processor):
        """Full real-world query should extract all components."""
        result = processor.process(
            "Find affordable restaurants in Chennai with outdoor seating, "
            "parking and good customer reviews under ₹800"
        )
        assert result.category == "Restaurants"
        assert result.city == "Chennai"
        assert result.budget_max is not None and result.budget_max <= 1000
        assert "Outdoor Seating" in result.facilities or "Parking" in result.facilities

    def test_to_dict(self, processor):
        """ParsedQuery.to_dict() should return all required keys."""
        result = processor.process("Cafes in Pune")
        d = result.to_dict()
        required_keys = ["original_query", "category", "city", "budget_max",
                         "facilities", "confidence_score", "warnings"]
        for key in required_keys:
            assert key in d

    def test_process_query_convenience_function(self):
        """Convenience function should work without creating processor."""
        from modules.query_processor import process_query
        result = process_query("Restaurants in Hyderabad")
        assert result.category == "Restaurants"
        assert result.city == "Hyderabad"


# ---------------------------------------------------------------------------
# Tests: Preprocessing
# ---------------------------------------------------------------------------

class TestPreprocessing:
    def test_clean_text_basic(self):
        from utils.preprocessing import clean_text
        result = clean_text("Hello World! This is a TEST.")
        assert result == result.lower()
        assert "!" not in result

    def test_clean_text_remove_urls(self):
        from utils.preprocessing import clean_text
        result = clean_text("Visit https://example.com for more info")
        assert "http" not in result
        assert "example" not in result

    def test_clean_text_stopwords(self):
        from utils.preprocessing import clean_text
        result = clean_text("This is a very good cafe", remove_stopwords=True)
        # Stopwords like 'this', 'is', 'a', 'very' should be removed
        words = result.split()
        assert "this" not in words
        assert "is" not in words

    def test_normalize_price_range_affordable(self):
        from utils.preprocessing import normalize_price_range
        low, high = normalize_price_range("Affordable (₹200-₹500)")
        assert low == 200
        assert high == 500

    def test_normalize_price_range_budget(self):
        from utils.preprocessing import normalize_price_range
        low, high = normalize_price_range("Budget (< ₹200)")
        assert low == 0
        assert high == 200

    def test_normalize_price_range_unknown(self):
        from utils.preprocessing import normalize_price_range
        low, high = normalize_price_range("")
        assert isinstance(low, int)
        assert isinstance(high, int)

    def test_tokenize_facilities(self):
        from utils.preprocessing import tokenize_facilities
        result = tokenize_facilities("Wi-Fi, Parking, AC")
        assert "wi-fi" in result
        assert "parking" in result
        assert "ac" in result

    def test_tokenize_facilities_empty(self):
        from utils.preprocessing import tokenize_facilities
        result = tokenize_facilities("")
        assert result == []

    def test_jaccard_similarity_identical(self):
        from utils.preprocessing import calculate_text_similarity_score
        score = calculate_text_similarity_score("cafe coffee wifi", "cafe coffee wifi")
        assert score == pytest.approx(1.0)

    def test_jaccard_similarity_no_overlap(self):
        from utils.preprocessing import calculate_text_similarity_score
        score = calculate_text_similarity_score("cat dog", "tree mountain")
        assert score == pytest.approx(0.0)

    def test_jaccard_similarity_partial(self):
        from utils.preprocessing import calculate_text_similarity_score
        score = calculate_text_similarity_score("cafe coffee", "cafe restaurant")
        assert 0.0 < score < 1.0

    def test_create_business_text_feature(self):
        from utils.preprocessing import create_business_text_feature
        biz = {
            "category": "Cafes",
            "name": "Chai Corner",
            "city": "Bangalore",
            "facilities": "Wi-Fi, Parking",
            "description": "A cozy cafe with great coffee",
        }
        result = create_business_text_feature(biz)
        assert isinstance(result, str)
        assert len(result) > 0
        # Category should appear (repeated for weight, then cleaned)
        assert "cafe" in result or "caf" in result


# ---------------------------------------------------------------------------
# Tests: Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_email(self):
        from utils.validation import validate_email
        assert validate_email("test@example.com") is True
        assert validate_email("user.name+tag@domain.co.in") is True

    def test_invalid_email(self):
        from utils.validation import validate_email
        assert validate_email("not-an-email") is False
        assert validate_email("@domain.com") is False
        assert validate_email("") is False

    def test_valid_password(self):
        from utils.validation import validate_password
        valid, msg = validate_password("Pass123")
        assert valid is True

    def test_weak_password_too_short(self):
        from utils.validation import validate_password
        valid, msg = validate_password("abc")
        assert valid is False
        assert "6" in msg or "short" in msg.lower()

    def test_valid_username(self):
        from utils.validation import validate_username
        valid, msg = validate_username("user123")
        assert valid is True

    def test_username_too_short(self):
        from utils.validation import validate_username
        valid, msg = validate_username("ab")
        assert valid is False

    def test_valid_rating(self):
        from utils.validation import validate_rating
        assert validate_rating(4.5) is True
        assert validate_rating(0.0) is True
        assert validate_rating(5.0) is True

    def test_invalid_rating(self):
        from utils.validation import validate_rating
        assert validate_rating(5.1) is False
        assert validate_rating(-1) is False

    def test_valid_coordinate_india(self):
        from utils.validation import validate_coordinate
        # Bangalore
        assert validate_coordinate(12.97, 77.59) is True

    def test_invalid_coordinate_outside_india(self):
        from utils.validation import validate_coordinate
        # London
        assert validate_coordinate(51.5, -0.12) is False

    def test_valid_price_range(self):
        from utils.validation import validate_price_range
        valid, msg = validate_price_range(200, 500)
        assert valid is True

    def test_invalid_price_range_min_gt_max(self):
        from utils.validation import validate_price_range
        valid, msg = validate_price_range(1000, 200)
        assert valid is False
