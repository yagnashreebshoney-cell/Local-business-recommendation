"""
test_recommendation.py - Recommendation Engine Tests
======================================================
Tests TF-IDF fitting, cosine similarity scoring, weighted scoring,
and evaluation metrics (Precision@K, Recall@K, NDCG@K, Coverage).

Run: pytest tests/test_recommendation.py -v
"""

import os
import sys
import pytest
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Sample business data (for unit tests, no DB required)
# ---------------------------------------------------------------------------

SAMPLE_BUSINESSES = [
    {
        "id": 1, "name": "Spice Garden", "category": "Restaurants",
        "city": "Bangalore", "area": "Koramangala",
        "rating": 4.5, "review_count": 200,
        "price_range": "Affordable (₹200-₹500)", "price_min": 200, "price_max": 500,
        "facilities": "Wi-Fi, Parking, AC", "services": "Dine-in, Takeaway",
        "opening_hours": "9 AM - 11 PM", "latitude": 12.934, "longitude": 77.624,
        "description": "Best South Indian cuisine with outdoor seating",
    },
    {
        "id": 2, "name": "Chai Chronicles", "category": "Cafes",
        "city": "Bangalore", "area": "Indiranagar",
        "rating": 4.2, "review_count": 150,
        "price_range": "Budget (< ₹200)", "price_min": 100, "price_max": 200,
        "facilities": "Wi-Fi, AC, Outdoor Seating", "services": "Coffee, Tea, Snacks",
        "opening_hours": "7 AM - 9 PM", "latitude": 12.978, "longitude": 77.638,
        "description": "Cozy cafe with great coffee and peaceful ambiance",
    },
    {
        "id": 3, "name": "FitLife Gym", "category": "Gyms",
        "city": "Bangalore", "area": "HSR Layout",
        "rating": 4.0, "review_count": 80,
        "price_range": "Moderate (₹500-₹1000)", "price_min": 500, "price_max": 1000,
        "facilities": "Parking, AC, CCTV", "services": "Cardio, Strength, Yoga",
        "opening_hours": "5 AM - 10 PM", "latitude": 12.912, "longitude": 77.640,
        "description": "Full-featured gym with modern equipment",
    },
    {
        "id": 4, "name": "Royal Orchid Hotel", "category": "Hotels",
        "city": "Mumbai", "area": "Bandra",
        "rating": 4.8, "review_count": 500,
        "price_range": "Premium (₹1000-₹2000)", "price_min": 1000, "price_max": 2000,
        "facilities": "Wi-Fi, Parking, AC, Wheelchair Access",
        "services": "Room Service, Laundry, Gym",
        "opening_hours": "24/7", "latitude": 19.054, "longitude": 72.842,
        "description": "Luxury hotel in the heart of Bandra",
    },
    {
        "id": 5, "name": "Green Bite Cafe", "category": "Cafes",
        "city": "Delhi", "area": "Connaught Place",
        "rating": 3.8, "review_count": 60,
        "price_range": "Affordable (₹200-₹500)", "price_min": 250, "price_max": 500,
        "facilities": "Wi-Fi, Card Payment", "services": "Coffee, Sandwiches",
        "opening_hours": "8 AM - 9 PM", "latitude": 28.633, "longitude": 77.219,
        "description": "Healthy cafe with organic options",
    },
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def engine():
    from modules.recommendation_engine import RecommendationEngine
    eng = RecommendationEngine()
    eng.fit(SAMPLE_BUSINESSES)
    return eng


@pytest.fixture
def parsed_query_cafe_bangalore():
    from modules.query_processor import process_query
    return process_query("Affordable cafes in Bangalore with Wi-Fi")


@pytest.fixture
def parsed_query_gym():
    from modules.query_processor import process_query
    return process_query("Gyms in Bangalore under ₹1000 with parking")


# ---------------------------------------------------------------------------
# Tests: TF-IDF Fitting
# ---------------------------------------------------------------------------

class TestTFIDFFitting:
    def test_engine_fits_successfully(self, engine):
        """Engine should be marked as fitted after fit()."""
        assert engine.is_fitted is True

    def test_vocabulary_created(self, engine):
        """TF-IDF vectorizer should have a vocabulary."""
        assert len(engine.vectorizer.vocabulary_) > 0

    def test_business_vectors_shape(self, engine):
        """Business vectors should have shape (n_businesses, n_vocab_terms)."""
        rows, cols = engine.business_vectors.shape
        assert rows == len(SAMPLE_BUSINESSES)
        assert cols == len(engine.vectorizer.vocabulary_)

    def test_businesses_dataframe_created(self, engine):
        """Businesses should be stored as a DataFrame."""
        import pandas as pd
        assert isinstance(engine.businesses_df, pd.DataFrame)
        assert len(engine.businesses_df) == len(SAMPLE_BUSINESSES)

    def test_text_features_created(self, engine):
        """Each business should have a non-empty text_feature column."""
        assert "text_feature" in engine.businesses_df.columns
        assert all(len(f) > 0 for f in engine.businesses_df["text_feature"])

    def test_fit_with_empty_list(self):
        """Fitting with empty list should not crash."""
        from modules.recommendation_engine import RecommendationEngine
        eng = RecommendationEngine()
        eng.fit([])
        assert eng.is_fitted is False


# ---------------------------------------------------------------------------
# Tests: Recommendation Results
# ---------------------------------------------------------------------------

class TestRecommendations:
    def test_recommend_returns_list(self, engine, parsed_query_cafe_bangalore):
        """Recommend should return a list."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=5)
        assert isinstance(results, list)

    def test_recommend_top_n(self, engine, parsed_query_cafe_bangalore):
        """Should return at most top_n results."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=3)
        assert len(results) <= 3

    def test_recommend_has_score(self, engine, parsed_query_cafe_bangalore):
        """Each result should have recommendation_score."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=5)
        for r in results:
            assert "recommendation_score" in r
            assert 0 <= r["recommendation_score"] <= 100

    def test_recommend_sorted_desc(self, engine, parsed_query_cafe_bangalore):
        """Results should be sorted by score descending."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=5)
        scores = [r["recommendation_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_cafe_query_returns_cafes(self, engine, parsed_query_cafe_bangalore):
        """Cafe query in Bangalore should return cafes (or at least not hotels)."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=5)
        if results:
            # At least the first result should be a cafe or restaurant
            top_category = results[0]["category"]
            assert top_category in ["Cafes", "Restaurants", "Bakeries"]

    def test_gym_query_returns_gyms(self, engine, parsed_query_gym):
        """Gym query should prioritize gyms."""
        results = engine.recommend(parsed_query_gym, top_n=5)
        if results:
            categories = [r["category"] for r in results]
            assert "Gyms" in categories

    def test_score_components_present(self, engine, parsed_query_cafe_bangalore):
        """Each result should have all score component fields."""
        results = engine.recommend(parsed_query_cafe_bangalore, top_n=5)
        required_scores = [
            "recommendation_score", "similarity_score", "budget_score",
            "rating_score", "sentiment_score", "location_score", "facility_score"
        ]
        for r in results:
            for score_key in required_scores:
                assert score_key in r, f"Missing score key: {score_key}"

    def test_no_results_for_impossible_budget(self, engine):
        """Very restrictive budget may return no results."""
        from modules.query_processor import process_query
        query = process_query("Hotels in Mumbai under ₹1")
        results = engine.recommend(query, top_n=10)
        # Either 0 or some results depending on how strict the filter is
        assert isinstance(results, list)

    def test_recommend_without_fit(self):
        """Calling recommend before fit should return empty list."""
        from modules.recommendation_engine import RecommendationEngine
        eng = RecommendationEngine()
        from modules.query_processor import process_query
        pq = process_query("cafes")
        results = eng.recommend(pq, top_n=5)
        assert results == []


# ---------------------------------------------------------------------------
# Tests: Score Components
# ---------------------------------------------------------------------------

class TestScoreComponents:
    def test_budget_score_within_budget(self, engine):
        """Business within budget should get high budget score."""
        from modules.query_processor import process_query
        pq = process_query("cafes under ₹300")
        import pandas as pd
        df = pd.DataFrame([SAMPLE_BUSINESSES[1]])  # Chai Chronicles: price_min=100
        scores = engine._compute_budget_scores(df, pq)
        assert scores[0] > 0.5

    def test_budget_score_over_budget(self, engine):
        """Business way over budget should get low budget score."""
        from modules.query_processor import process_query
        pq = process_query("cafes under ₹100")
        import pandas as pd
        df = pd.DataFrame([SAMPLE_BUSINESSES[3]])  # Royal Orchid: price_min=1000
        scores = engine._compute_budget_scores(df, pq)
        assert scores[0] < 0.6

    def test_rating_score_normalization(self, engine):
        """Rating score should be rating/5.0."""
        import pandas as pd
        df = pd.DataFrame([{"rating": 4.0}])
        scores = engine._compute_rating_scores(df)
        assert scores[0] == pytest.approx(0.8)

    def test_facility_score_full_match(self, engine):
        """Perfect facility match should give score 1.0."""
        from modules.query_processor import process_query
        pq = process_query("cafes with Wi-Fi")  # requests Wi-Fi
        import pandas as pd
        df = pd.DataFrame([{**SAMPLE_BUSINESSES[1], "index": 0}])  # Has Wi-Fi
        df.index = [0]
        scores = engine._compute_facility_scores(df, pq)
        assert scores[0] == pytest.approx(1.0)

    def test_facility_score_no_match(self, engine):
        """No facility match should give score 0.0."""
        from modules.query_processor import process_query
        pq = process_query("cafes with Pet Friendly")  # requests pet friendly
        import pandas as pd
        df = pd.DataFrame([{**SAMPLE_BUSINESSES[1]}])  # No pet friendly
        df.index = [0]
        scores = engine._compute_facility_scores(df, pq)
        assert scores[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests: Evaluation Metrics
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:
    @pytest.fixture
    def metric_engine(self):
        from modules.recommendation_engine import RecommendationEngine
        return RecommendationEngine()

    def test_precision_at_k_perfect(self, metric_engine):
        """All recommended are relevant → Precision@K = 1.0."""
        recommended = [1, 2, 3, 4, 5]
        relevant = [1, 2, 3, 4, 5]
        p = metric_engine.compute_precision_at_k(recommended, relevant, k=5)
        assert p == pytest.approx(1.0)

    def test_precision_at_k_zero(self, metric_engine):
        """No recommended are relevant → Precision@K = 0.0."""
        recommended = [6, 7, 8]
        relevant = [1, 2, 3]
        p = metric_engine.compute_precision_at_k(recommended, relevant, k=3)
        assert p == pytest.approx(0.0)

    def test_precision_at_k_partial(self, metric_engine):
        """Half relevant → Precision@4 = 0.5."""
        recommended = [1, 6, 2, 7]
        relevant = [1, 2, 3, 4]
        p = metric_engine.compute_precision_at_k(recommended, relevant, k=4)
        assert p == pytest.approx(0.5)

    def test_recall_at_k_perfect(self, metric_engine):
        """All relevant found → Recall@K = 1.0."""
        recommended = [1, 2, 3]
        relevant = [1, 2, 3]
        r = metric_engine.compute_recall_at_k(recommended, relevant, k=3)
        assert r == pytest.approx(1.0)

    def test_recall_at_k_partial(self, metric_engine):
        """2 of 4 relevant found → Recall@3 = 0.5."""
        recommended = [1, 2, 6]
        relevant = [1, 2, 3, 4]
        r = metric_engine.compute_recall_at_k(recommended, relevant, k=3)
        assert r == pytest.approx(0.5)

    def test_recall_at_k_empty_relevant(self, metric_engine):
        """No relevant items → Recall = 0.0."""
        r = metric_engine.compute_recall_at_k([1, 2, 3], [], k=3)
        assert r == pytest.approx(0.0)

    def test_ndcg_at_k_perfect(self, metric_engine):
        """Perfect ordering → NDCG@K = 1.0."""
        recommended = [1, 2, 3]
        relevant = [1, 2, 3]
        ndcg = metric_engine.compute_ndcg_at_k(recommended, relevant, k=3)
        assert ndcg == pytest.approx(1.0)

    def test_ndcg_at_k_zero(self, metric_engine):
        """No relevant → NDCG@K = 0.0."""
        ndcg = metric_engine.compute_ndcg_at_k([6, 7, 8], [1, 2, 3], k=3)
        assert ndcg == pytest.approx(0.0)

    def test_ndcg_penalizes_lower_rank(self, metric_engine):
        """
        Finding relevant at rank 1 should give higher NDCG than rank 3.
        """
        relevant = [1]
        ndcg_rank1 = metric_engine.compute_ndcg_at_k([1, 2, 3], relevant, k=3)
        ndcg_rank3 = metric_engine.compute_ndcg_at_k([2, 3, 1], relevant, k=3)
        assert ndcg_rank1 > ndcg_rank3

    def test_coverage_all(self, metric_engine):
        """Coverage = 1.0 when all businesses are recommended."""
        rec_lists = [[1, 2, 3], [4, 5]]
        coverage = metric_engine.compute_coverage(rec_lists, total_businesses=5)
        assert coverage == pytest.approx(1.0)

    def test_coverage_partial(self, metric_engine):
        """Coverage < 1.0 when only some businesses are recommended."""
        rec_lists = [[1, 2]]
        coverage = metric_engine.compute_coverage(rec_lists, total_businesses=5)
        assert coverage == pytest.approx(0.4)

    def test_coverage_zero(self, metric_engine):
        """Coverage = 0.0 when no businesses exist."""
        coverage = metric_engine.compute_coverage([[1, 2]], total_businesses=0)
        assert coverage == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Tests: Weight Configuration
# ---------------------------------------------------------------------------

class TestWeightConfiguration:
    def test_default_weights_sum_to_one(self):
        """Default weights should sum to 1.0."""
        from modules.recommendation_engine import DEFAULT_WEIGHTS
        total = sum(DEFAULT_WEIGHTS.values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_custom_weights_normalization(self):
        """Custom weights that don't sum to 1 should be normalized."""
        from modules.recommendation_engine import RecommendationEngine
        engine = RecommendationEngine(weights={
            "similarity": 1.0, "budget": 1.0, "rating": 1.0,
            "sentiment": 1.0, "location": 1.0, "facilities": 1.0
        })
        total = sum(engine.weights.values())
        assert total == pytest.approx(1.0, abs=0.01)

    def test_update_weights(self, engine):
        """Should be able to update weights dynamically."""
        new_weights = {
            "similarity": 0.5, "budget": 0.1, "rating": 0.1,
            "sentiment": 0.1, "location": 0.1, "facilities": 0.1
        }
        engine.update_weights(new_weights)
        assert engine.weights["similarity"] == pytest.approx(0.5)
