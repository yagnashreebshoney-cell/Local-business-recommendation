"""
recommendation_engine.py - Hybrid Business Recommendation System
=================================================================
This is the CORE ML module of the application.

ALGORITHM OVERVIEW:
We use a Hybrid Recommendation approach combining:

1. CONTENT-BASED FILTERING (using TF-IDF + Cosine Similarity):
   - Represent each business as a text "document" (category, description,
     facilities, services, etc.)
   - Represent the user's query as a document
   - Compute cosine similarity between query doc and all business docs
   - Businesses most similar to what the user wants rank highest

2. WEIGHTED SCORING (combining multiple signals):
   Each business gets a final score = weighted sum of:
   - Text/Requirement Similarity (TF-IDF cosine)  → 30%
   - Budget Compatibility                           → 20%
   - Business Rating (normalized 0-5)              → 15%
   - Customer Review Sentiment                      → 15%
   - Location Relevance                             → 10%
   - Facilities Matching                            → 10%

WHY HYBRID?
Pure content-based filtering misses rating quality; pure collaborative
filtering needs lots of user interaction data we don't have yet.
Combining both gives better, explainable results.

TF-IDF Explanation:
  TF (Term Frequency): How often a word appears in a document.
  IDF (Inverse Document Frequency): How rare a word is across all documents.
  TF-IDF = TF × IDF → words that are frequent in this doc but rare overall
  get high scores, making them good discriminators.

Cosine Similarity:
  Measures the angle between two vectors.
  cos(θ) = (A · B) / (|A| × |B|)
  Range: 0 (no similarity) to 1 (identical direction/meaning).
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

from utils.preprocessing import (
    create_business_text_feature,
    normalize_price_range,
    tokenize_facilities,
    clean_text,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default recommendation weights (configurable)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS = {
    "similarity": 0.25,   # TF-IDF cosine similarity
    "budget": 0.10,       # Budget compatibility
    "rating": 0.20,       # Business star rating
    "sentiment": 0.20,    # Customer review sentiment & volume
    "location": 0.20,     # Haversine distance & area relevance
    "facilities": 0.05,   # Facilities matching
}


class RecommendationEngine:
    """
    Hybrid recommendation engine combining TF-IDF content filtering
    with multi-factor weighted scoring.

    Usage:
        engine = RecommendationEngine()
        engine.fit(businesses_df)
        results = engine.recommend(parsed_query, top_n=10)
    """

    def __init__(self, weights: Optional[Dict] = None):
        self.weights = weights or DEFAULT_WEIGHTS.copy()
        self._validate_weights()

        # TF-IDF model (trained on all business text features)
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),   # Unigrams and bigrams
            min_df=1,
            sublinear_tf=True,    # Apply log normalization to TF
        )
        self.business_vectors = None   # TF-IDF matrix of all businesses
        self.businesses_df = None      # Original dataframe
        self.is_fitted = False

    # -----------------------------------------------------------------------
    # Training / Fitting
    # -----------------------------------------------------------------------

    def fit(self, businesses: List[Dict]) -> None:
        """
        Build the TF-IDF index from business records.

        Args:
            businesses: List of business dictionaries from the database.
        """
        if not businesses:
            logger.warning("No businesses provided to fit the recommendation engine.")
            return

        self.businesses_df = pd.DataFrame(businesses)

        # Create text features for each business
        # This converts each business into a "document" for TF-IDF
        self.businesses_df["text_feature"] = self.businesses_df.apply(
            lambda row: create_business_text_feature(row.to_dict()), axis=1
        )

        # Fit TF-IDF vectorizer and transform all business documents
        # Result: matrix of shape (n_businesses, n_vocab_terms)
        try:
            self.business_vectors = self.vectorizer.fit_transform(
                self.businesses_df["text_feature"].fillna("")
            )
            self.is_fitted = True
            logger.info(
                f"TF-IDF fitted on {len(businesses)} businesses. "
                f"Vocabulary size: {len(self.vectorizer.vocabulary_)}"
            )
        except Exception as e:
            logger.error(f"TF-IDF fitting failed: {e}")
            self.is_fitted = False

    # -----------------------------------------------------------------------
    # Recommendation
    # -----------------------------------------------------------------------

    def recommend(
        self,
        parsed_query,
        top_n: int = 10,
        sentiment_data: Optional[Dict] = None,
        user_lat: Optional[float] = None,
        user_lon: Optional[float] = None,
        max_distance_km: Optional[float] = None,
    ) -> List[Dict]:
        """
        Generate ranked business recommendations for a parsed query,
        comparing distance, rating, reviews/sentiment, budget, and text match.

        Args:
            parsed_query: ParsedQuery object from query_processor.
            top_n: Number of recommendations to return.
            sentiment_data: Dict mapping business_id → sentiment score (-1 to 1).
            user_lat: Optional user reference latitude for Haversine distance.
            user_lon: Optional user reference longitude for Haversine distance.
            max_distance_km: Optional maximum distance filter in km.

        Returns:
            List of business dicts with added 'recommendation_score',
            'distance_km', and individual factor scores for explanation.
        """
        if not self.is_fitted or self.businesses_df is None:
            logger.warning("Engine not fitted. Call fit() first.")
            return []

        df = self.businesses_df.copy()

        # Step 1: Pre-filter by city and category (hard filters)
        df = self._apply_hard_filters(df, parsed_query)

        if df.empty:
            logger.info("No businesses match the hard filters.")
            return []

        # Step 1b: Resolve reference coordinates & compute Haversine distance
        if (user_lat is None or user_lon is None) and (
            getattr(parsed_query, "city", None) or getattr(parsed_query, "area", None)
        ):
            try:
                from utils.location_utils import get_reference_coordinates
                coords = get_reference_coordinates(
                    getattr(parsed_query, "city", None),
                    getattr(parsed_query, "area", None),
                )
                if coords:
                    user_lat, user_lon = coords
            except Exception:
                pass

        if user_lat is not None and user_lon is not None:
            from utils.location_utils import haversine_distance
            distances = []
            for _, row in df.iterrows():
                lat, lon = row.get("latitude"), row.get("longitude")
                if pd.notna(lat) and pd.notna(lon):
                    distances.append(haversine_distance(user_lat, user_lon, float(lat), float(lon)))
                else:
                    distances.append(None)
            df["distance_km"] = distances

            effective_max_dist = max_distance_km or getattr(parsed_query, "max_distance_km", None)
            if effective_max_dist and effective_max_dist > 0:
                within = df[df["distance_km"].notna() & (df["distance_km"] <= float(effective_max_dist))]
                if not within.empty:
                    df = within
        else:
            df["distance_km"] = None

        # Step 2: Compute individual score components
        query_text = self._build_query_document(parsed_query)
        similarity_scores = self._compute_similarity_scores(query_text, df)
        budget_scores = self._compute_budget_scores(df, parsed_query)
        rating_scores = self._compute_rating_scores(df)
        sentiment_scores = self._compute_sentiment_scores(df, sentiment_data)
        location_scores = self._compute_location_scores(df, parsed_query)
        facility_scores = self._compute_facility_scores(df, parsed_query)

        # Blend review volume confidence gently into rating quality for final ranking
        if "review_count" in df.columns:
            rev_counts = df["review_count"].fillna(0).astype(float).values
            max_rev = max(float(np.max(rev_counts)), 1.0)
            rev_confidence = np.log1p(rev_counts) / np.log1p(max_rev)
            effective_rating = 0.80 * rating_scores + 0.20 * rev_confidence
        else:
            effective_rating = rating_scores

        # Step 3: Compute weighted final score
        w = self.weights
        final_scores = (
            w["similarity"]  * similarity_scores  +
            w["budget"]      * budget_scores       +
            w["rating"]      * effective_rating    +
            w["sentiment"]   * sentiment_scores    +
            w["location"]    * location_scores     +
            w["facilities"]  * facility_scores
        )

        # Step 4: Attach scores to dataframe and sort
        df = df.copy()
        df["recommendation_score"] = np.round(final_scores * 100, 1)  # As percentage
        df["similarity_score"]    = np.round(similarity_scores * 100, 1)
        df["budget_score"]        = np.round(budget_scores * 100, 1)
        df["rating_score"]        = np.round(rating_scores * 100, 1)
        df["sentiment_score"]     = np.round(sentiment_scores * 100, 1)
        df["location_score"]      = np.round(location_scores * 100, 1)
        df["facility_score"]      = np.round(facility_scores * 100, 1)

        # Sort by final score descending
        df = df.sort_values("recommendation_score", ascending=False)

        # Return top-N as list of dicts
        top_results = df.head(top_n)
        records = top_results.to_dict(orient="records")
        for r in records:
            if pd.isna(r.get("distance_km")):
                r["distance_km"] = None
        return records

    # -----------------------------------------------------------------------
    # Hard Filters
    # -----------------------------------------------------------------------

    def _apply_hard_filters(self, df: pd.DataFrame, parsed_query) -> pd.DataFrame:
        """
        Apply mandatory filters (city, category) before scoring.
        These are hard constraints, not soft preferences.
        """
        # Filter by city (case-insensitive)
        if parsed_query.city:
            city_mask = df["city"].str.lower() == parsed_query.city.lower()
            filtered = df[city_mask]
            if not filtered.empty:
                df = filtered
            # If no match, don't filter (show all cities)

        # Filter by category
        if parsed_query.category:
            cat_mask = df["category"].str.lower() == parsed_query.category.lower()
            filtered = df[cat_mask]
            if not filtered.empty:
                df = filtered

        # Filter by budget (hard max constraint only)
        if parsed_query.budget_max:
            budget_mask = df["price_min"].fillna(0) <= parsed_query.budget_max
            filtered = df[budget_mask]
            if not filtered.empty:
                df = filtered

        return df

    # -----------------------------------------------------------------------
    # Score Components
    # -----------------------------------------------------------------------

    def _build_query_document(self, parsed_query) -> str:
        """
        Convert ParsedQuery into a text document for TF-IDF similarity.
        We repeat important terms to give them more weight.
        """
        parts = []
        if parsed_query.category:
            parts.extend([parsed_query.category] * 3)
        if parsed_query.city:
            parts.extend([parsed_query.city] * 2)
        if parsed_query.area:
            parts.append(parsed_query.area)
        if parsed_query.facilities:
            parts.extend(parsed_query.facilities * 2)
        if parsed_query.price_range_label:
            parts.append(parsed_query.price_range_label)
        if parsed_query.keywords:
            parts.extend(parsed_query.keywords)
        return clean_text(" ".join(parts))

    def _compute_similarity_scores(self, query_text: str, df: pd.DataFrame) -> np.ndarray:
        """
        Compute TF-IDF cosine similarity between query and each business.

        Returns array of floats in [0, 1].
        """
        if not query_text.strip() or not self.is_fitted:
            return np.ones(len(df)) * 0.5  # Neutral score

        try:
            # Transform query using the FITTED vectorizer (not refit)
            query_vector = self.vectorizer.transform([query_text])

            # Get the rows in the TF-IDF matrix corresponding to our filtered df
            indices = df.index.tolist()
            business_subset = self.business_vectors[indices]

            # Cosine similarity: (n_query=1, n_businesses)
            similarities = cosine_similarity(query_vector, business_subset).flatten()
            return similarities
        except Exception as e:
            logger.error(f"Similarity computation failed: {e}")
            return np.ones(len(df)) * 0.5

    def _compute_budget_scores(self, df: pd.DataFrame, parsed_query) -> np.ndarray:
        """
        Score businesses based on how well they match the user's budget.

        Score = 1.0 if business price_min <= user budget_max
              = 0.5 if no budget preference specified
              = 0.0 if business is way over budget
        """
        scores = np.ones(len(df)) * 0.5

        if parsed_query.budget_max is None and parsed_query.budget_min is None:
            return scores

        for i, (_, row) in enumerate(df.iterrows()):
            price_min = row.get("price_min", 0) or 0
            price_max = row.get("price_max", 10000) or 10000

            if parsed_query.budget_max:
                if price_min <= parsed_query.budget_max:
                    # Perfect fit: business starts within user's budget
                    # How much of the budget is "saved"?
                    budget_ratio = max(0.0, 1.0 - price_min / max(parsed_query.budget_max, 1))
                    scores[i] = 0.5 + 0.5 * budget_ratio
                else:
                    # Over budget: penalize proportionally
                    overshoot = price_min / max(parsed_query.budget_max, 1) - 1
                    scores[i] = max(0.0, 1.0 - overshoot * 0.5)

        return np.clip(scores, 0.0, 1.0)

    def _compute_rating_scores(self, df: pd.DataFrame) -> np.ndarray:
        """
        Normalize business ratings (0-5 scale) to [0, 1].
        """
        ratings = df["rating"].fillna(3.0).astype(float).values
        # Normalize: rating/5
        normalized = ratings / 5.0
        return np.clip(normalized, 0.0, 1.0)

    def _compute_sentiment_scores(
        self, df: pd.DataFrame, sentiment_data: Optional[Dict]
    ) -> np.ndarray:
        """
        Score businesses based on customer review sentiment.

        Args:
            sentiment_data: Dict of {business_id: compound_score (-1 to 1)}.
        """
        if not sentiment_data:
            # Fall back to rating as proxy for sentiment
            return self._compute_rating_scores(df)

        scores = np.ones(len(df)) * 0.5  # Neutral default
        for i, (_, row) in enumerate(df.iterrows()):
            bid = row.get("id")
            if bid and bid in sentiment_data:
                # Map compound score from [-1, 1] to [0, 1]
                compound = sentiment_data[bid]
                scores[i] = (compound + 1.0) / 2.0

        return np.clip(scores, 0.0, 1.0)

    def _compute_location_scores(self, df: pd.DataFrame, parsed_query) -> np.ndarray:
        """
        Score businesses based on Haversine distance and city/area relevance.
        - When distance_km is available: closer businesses get higher scores (0 km -> 1.0, 5 km -> ~0.65, 12 km -> ~0.32).
        - Area match adds a bonus up to 1.0.
        - Falls back to city/area text match when coordinates are absent.
        """
        has_distances = "distance_km" in df.columns and df["distance_km"].notna().any()
        if not has_distances and not parsed_query.city and not parsed_query.area:
            return np.ones(len(df)) * 0.5

        scores = np.ones(len(df)) * 0.5
        for i, (_, row) in enumerate(df.iterrows()):
            dist = row.get("distance_km") if "distance_km" in df.columns else None
            if dist is not None and pd.notna(dist):
                # Smooth exponential proximity curve (8 km scale)
                score = float(np.exp(-float(dist) / 8.0))
                if parsed_query.area and parsed_query.area.lower() in str(row.get("area", "")).lower():
                    score = min(1.0, score + 0.15)
                scores[i] = np.clip(score, 0.05, 1.0)
            else:
                score = 0.3
                if parsed_query.city and str(row.get("city", "")).lower() == parsed_query.city.lower():
                    score += 0.5
                if parsed_query.area and parsed_query.area.lower() in str(row.get("area", "")).lower():
                    score += 0.2
                scores[i] = min(score, 1.0)

        return scores

    def _compute_facility_scores(self, df: pd.DataFrame, parsed_query) -> np.ndarray:
        """
        Score based on how many of the user's requested facilities are available.

        Score = matched_facilities / requested_facilities
        """
        if not parsed_query.facilities:
            return np.ones(len(df)) * 0.5

        requested = set(f.lower() for f in parsed_query.facilities)
        scores = np.zeros(len(df))

        for i, (_, row) in enumerate(df.iterrows()):
            available = set(tokenize_facilities(str(row.get("facilities", ""))))
            if not requested:
                scores[i] = 1.0
            else:
                matched = requested & available
                scores[i] = len(matched) / len(requested)

        return np.clip(scores, 0.0, 1.0)

    # -----------------------------------------------------------------------
    # Validation & Utilities
    # -----------------------------------------------------------------------

    def _validate_weights(self) -> None:
        """Ensure weights sum to approximately 1.0."""
        total = sum(self.weights.values())
        if not (0.99 <= total <= 1.01):
            # Normalize if needed
            for k in self.weights:
                self.weights[k] /= total
            logger.warning(f"Weights did not sum to 1. Normalized to: {self.weights}")

    def update_weights(self, new_weights: Dict) -> None:
        """Allow dynamic weight updates (e.g., from admin panel)."""
        self.weights = new_weights
        self._validate_weights()
        logger.info(f"Recommendation weights updated: {self.weights}")

    def get_weight_summary(self) -> Dict:
        """Return current weights as percentages for display."""
        return {k: f"{v*100:.0f}%" for k, v in self.weights.items()}

    # -----------------------------------------------------------------------
    # Evaluation Metrics
    # -----------------------------------------------------------------------

    def compute_precision_at_k(
        self,
        recommended_ids: List[int],
        relevant_ids: List[int],
        k: int,
    ) -> float:
        """
        Precision@K = (# relevant items in top-K) / K

        Answers: "Of the top K recommendations, what fraction are relevant?"

        Args:
            recommended_ids: Ordered list of recommended business IDs.
            relevant_ids: Ground truth set of relevant business IDs.
            k: Cutoff rank.

        Returns:
            Precision@K as a float [0.0, 1.0].
        """
        top_k = recommended_ids[:k]
        relevant_set = set(relevant_ids)
        hits = sum(1 for bid in top_k if bid in relevant_set)
        return hits / k if k > 0 else 0.0

    def compute_recall_at_k(
        self,
        recommended_ids: List[int],
        relevant_ids: List[int],
        k: int,
    ) -> float:
        """
        Recall@K = (# relevant items in top-K) / (# total relevant items)

        Answers: "Of all relevant items, how many did we find in top K?"

        Args:
            recommended_ids: Ordered list of recommended business IDs.
            relevant_ids: Ground truth set of relevant business IDs.
            k: Cutoff rank.

        Returns:
            Recall@K as a float [0.0, 1.0].
        """
        if not relevant_ids:
            return 0.0
        top_k = set(recommended_ids[:k])
        relevant_set = set(relevant_ids)
        hits = len(top_k & relevant_set)
        return hits / len(relevant_set)

    def compute_ndcg_at_k(
        self,
        recommended_ids: List[int],
        relevant_ids: List[int],
        k: int,
    ) -> float:
        """
        NDCG@K (Normalized Discounted Cumulative Gain)

        Rewards finding relevant items at higher ranks.
        A hit at rank 1 is worth more than a hit at rank 10.

        DCG@K = sum(rel_i / log2(i+1)) for i=1 to K
        NDCG@K = DCG@K / IDCG@K  (normalized by ideal DCG)

        Args:
            recommended_ids: Ordered list of recommended business IDs.
            relevant_ids: Ground truth set of relevant business IDs.
            k: Cutoff rank.

        Returns:
            NDCG@K as a float [0.0, 1.0].
        """
        relevant_set = set(relevant_ids)
        dcg = 0.0
        for i, bid in enumerate(recommended_ids[:k], start=1):
            if bid in relevant_set:
                dcg += 1.0 / np.log2(i + 1)

        # Ideal DCG: all relevant items at the top positions
        ideal_hits = min(len(relevant_ids), k)
        idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))

        return dcg / idcg if idcg > 0 else 0.0

    def compute_coverage(
        self,
        recommended_id_lists: List[List[int]],
        total_businesses: int,
    ) -> float:
        """
        Coverage = (# unique businesses recommended) / (# total businesses)

        Measures how much of the catalog the system recommends.
        A system that always recommends the same businesses has low coverage.

        Args:
            recommended_id_lists: List of recommendation lists (one per query).
            total_businesses: Total number of businesses in the catalog.

        Returns:
            Coverage as float [0.0, 1.0].
        """
        if total_businesses == 0:
            return 0.0
        all_recommended = set()
        for rec_list in recommended_id_lists:
            all_recommended.update(rec_list)
        return len(all_recommended) / total_businesses


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_engine_instance: Optional[RecommendationEngine] = None

def get_recommendation_engine() -> RecommendationEngine:
    """Return the shared RecommendationEngine instance."""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = RecommendationEngine()
    return _engine_instance


def build_engine_from_db(session, BusinessModel) -> RecommendationEngine:
    """
    Build and fit a RecommendationEngine from the current database contents.

    Args:
        session: SQLAlchemy session.
        BusinessModel: The Business ORM class.

    Returns:
        Fitted RecommendationEngine instance.
    """
    global _engine_instance
    businesses = session.query(BusinessModel).filter_by(is_active=True).all()
    business_dicts = []
    for b in businesses:
        business_dicts.append({
            "id": b.id,
            "name": b.name,
            "category": b.category,
            "city": b.city,
            "area": b.area,
            "address": b.address,
            "latitude": b.latitude,
            "longitude": b.longitude,
            "rating": b.rating,
            "review_count": b.review_count,
            "price_range": b.price_range,
            "price_min": b.price_min,
            "price_max": b.price_max,
            "facilities": b.facilities,
            "services": b.services,
            "opening_hours": b.opening_hours,
            "description": b.description,
        })

    engine = RecommendationEngine()
    engine.fit(business_dicts)
    _engine_instance = engine
    return engine
