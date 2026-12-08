"""
modules/search_engine.py - Full NLP Search Pipeline + History Utilities
=========================================================================
Implements the main natural_language_search() pipeline that powers the
AI Recommendations page, plus search history logging and analytics.

PIPELINE OVERVIEW:
  1. Parse user's natural language query  → ParsedQuery (NLP)
  2. Fetch all active businesses from DB
  3. Build + fit RecommendationEngine (TF-IDF)
  4. Get ranked recommendations with score breakdown
  5. Enrich with VADER sentiment for each business's reviews
  6. Re-rank incorporating sentiment scores
  7. Generate human-readable explanation for each result
  8. Save search to history (if logged in)
  9. Return final ranked list with explanations
"""

import json
import logging
from collections import Counter
from datetime import datetime
from typing import List, Dict, Any, Optional
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.db import get_db, SessionLocal
from database.models import SearchHistory

logger = logging.getLogger(__name__)


# ============================================================================
# MAIN NL SEARCH PIPELINE
# ============================================================================

def natural_language_search(
    query: str,
    top_n: int = 10,
    user_id: Optional[int] = None,
    category_override: Optional[str] = None,
    city_override: Optional[str] = None,
    budget_override: Optional[int] = None,
    facilities_filter: Optional[List[str]] = None,
    area_override: Optional[str] = None,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
    max_distance_km: Optional[float] = None,
    sort_by: str = "best",
) -> Dict[str, Any]:
    """
    Full end-to-end AI recommendation pipeline.

    Args:
        query:             Raw natural language query from the user.
        top_n:             How many results to return.
        user_id:           Logged-in user ID (for saving history).
        category_override: Explicit category from the UI dropdowns.
        city_override:     Explicit city from the UI dropdowns.
        budget_override:   Explicit max budget from the UI.
        facilities_filter: Explicit facilities from the UI multiselect.

    Returns:
        {
            "results":        List[Dict],  # ranked businesses with scores + explanations
            "parsed_query":   Dict,        # what the NLP detected
            "warnings":       List[str],   # NLP confidence warnings
            "total_found":    int,
            "query_text":     str,
        }
    """
    from modules.query_processor import process_query
    from modules.recommendation_engine import RecommendationEngine
    from modules.sentiment_analysis import analyze_business_reviews
    from modules.explanation_engine import generate_batch_explanations
    from database.models import Business, Review

    # ------------------------------------------------------------------
    # Step 1: Parse the query
    # ------------------------------------------------------------------
    parsed = process_query(query)

    # Apply UI overrides (user explicitly chose from dropdowns)
    if category_override and category_override not in ("All", "All Categories", "Auto-detect", ""):
        parsed.category = category_override
    if city_override and city_override not in ("All", "All Cities", "Auto-detect", ""):
        parsed.city = city_override
    if area_override and area_override not in ("All", "City Center", "Auto-detect", ""):
        parsed.area = area_override
    if budget_override and budget_override > 0:
        parsed.budget_max = budget_override
    if max_distance_km and max_distance_km > 0:
        parsed.max_distance_km = float(max_distance_km)
    if facilities_filter:
        # Merge: keep what NLP found + add UI selections
        existing = set(parsed.facilities)
        for f in facilities_filter:
            existing.add(f)
        parsed.facilities = list(existing)

    # Resolve reference coordinates for distance comparison
    if user_lat is None or user_lon is None:
        from utils.location_utils import get_reference_coordinates
        coords = get_reference_coordinates(parsed.city, parsed.area)
        if coords:
            user_lat, user_lon = coords

    warnings = list(parsed.warnings)

    # ------------------------------------------------------------------
    # Step 2: Fetch businesses from DB
    # ------------------------------------------------------------------
    businesses = []
    try:
        with get_db() as db:
            q = db.query(Business).filter(Business.is_active == True)

            # Pre-filter by category if detected (speeds up recommendation)
            if parsed.category:
                q = q.filter(Business.category == parsed.category)

            # Pre-filter by city if detected
            if parsed.city:
                q = q.filter(Business.city == parsed.city)

            biz_records = q.all()

            businesses = [
                {
                    "id": b.id,
                    "name": b.name,
                    "category": b.category or "",
                    "city": b.city or "",
                    "area": b.area or "",
                    "address": b.address or "",
                    "latitude": b.latitude,
                    "longitude": b.longitude,
                    "rating": float(b.rating or 0),
                    "review_count": int(b.review_count or 0),
                    "price_range": b.price_range or "",
                    "price_min": float(b.price_min or 0),
                    "price_max": float(b.price_max or 9999),
                    "facilities": b.facilities or "",
                    "services": b.services or "",
                    "opening_hours": b.opening_hours or "",
                    "description": b.description or "",
                }
                for b in biz_records
            ]
    except Exception as e:
        logger.error(f"DB fetch error in natural_language_search: {e}")
        return {
            "results": [],
            "parsed_query": parsed.to_dict(),
            "warnings": warnings + [f"Database error: {str(e)}"],
            "total_found": 0,
            "query_text": query,
        }

    if not businesses:
        # Try without city/category filter if nothing was found
        if parsed.city or parsed.category:
            warnings.append(
                f"No businesses found in '{parsed.city or ''}' for category "
                f"'{parsed.category or ''}'. Showing results from all locations."
            )
            try:
                with get_db() as db:
                    biz_records = db.query(Business).filter(Business.is_active == True).all()
                    businesses = [
                        {
                            "id": b.id, "name": b.name, "category": b.category or "",
                            "city": b.city or "", "area": b.area or "",
                            "address": b.address or "", "latitude": b.latitude,
                            "longitude": b.longitude, "rating": float(b.rating or 0),
                            "review_count": int(b.review_count or 0),
                            "price_range": b.price_range or "",
                            "price_min": float(b.price_min or 0),
                            "price_max": float(b.price_max or 9999),
                            "facilities": b.facilities or "", "services": b.services or "",
                            "opening_hours": b.opening_hours or "", "description": b.description or "",
                        }
                        for b in biz_records
                    ]
            except Exception as e:
                logger.error(f"Fallback DB fetch failed: {e}")

    if not businesses:
        return {
            "results": [],
            "parsed_query": parsed.to_dict(),
            "warnings": warnings + ["No businesses found in the database. Ask an admin to add some!"],
            "total_found": 0,
            "query_text": query,
        }

    # ------------------------------------------------------------------
    # Step 3: Build & fit recommendation engine
    # ------------------------------------------------------------------
    engine = RecommendationEngine()
    engine.fit(businesses)

    if not engine.is_fitted:
        return {
            "results": businesses[:top_n],
            "parsed_query": parsed.to_dict(),
            "warnings": warnings + ["Recommendation engine could not be initialized. Showing unranked results."],
            "total_found": len(businesses),
            "query_text": query,
        }

    # ------------------------------------------------------------------
    # Step 4: Get recommendations (with distance & score breakdown)
    # ------------------------------------------------------------------
    results = engine.recommend(
        parsed,
        top_n=max(top_n * 3, 25),
        user_lat=user_lat,
        user_lon=user_lon,
        max_distance_km=max_distance_km,
    )  # Over-fetch; re-rank after sentiment

    # ------------------------------------------------------------------
    # Step 5: Enrich each result with real VADER sentiment data
    # ------------------------------------------------------------------
    enriched = []
    try:
        with get_db() as db:
            for biz in results:
                biz_id = biz.get("id")
                reviews_raw = []
                if biz_id:
                    rev_records = (
                        db.query(Review)
                        .filter(Review.business_id == biz_id)
                        .order_by(Review.created_at.desc())
                        .all()
                    )
                    reviews_raw = [
                        {
                            "reviewer_name": r.reviewer_name,
                            "rating": float(r.rating or 0),
                            "review_text": r.review_text or "",
                        }
                        for r in rev_records
                    ]

                sentiment = analyze_business_reviews(reviews_raw)
                biz["sentiment_data"] = sentiment
                biz["reviews_list"] = reviews_raw[:3]
                biz["positive_percent"] = sentiment.get("positive_percent", 0.0)
                # Override the placeholder sentiment score with real VADER score
                real_sentiment_score = (sentiment.get("overall_sentiment_score", 0) + 1) / 2
                biz["sentiment_score"] = round(real_sentiment_score * 100, 1)
                enriched.append(biz)
    except Exception as e:
        logger.warning(f"Sentiment enrichment failed: {e}")
        enriched = results

    # ------------------------------------------------------------------
    # Step 6: Re-rank comparing Distance, Rating, Reviews & Relevance
    # ------------------------------------------------------------------
    w = engine.weights
    max_rev = max([float(b.get("review_count", 0) or 0) for b in enriched] + [1.0])
    import math
    for biz in enriched:
        sim   = biz.get("similarity_score", 0) / 100
        bud   = biz.get("budget_score",     0) / 100
        rat   = biz.get("rating_score",     0) / 100
        sent  = biz.get("sentiment_score",  0) / 100
        loc   = biz.get("location_score",   0) / 100
        fac   = biz.get("facility_score",   0) / 100

        rev_cnt = float(biz.get("review_count", 0) or 0)
        rev_conf = math.log1p(rev_cnt) / math.log1p(max_rev) if max_rev > 0 else 0.5
        effective_rating = 0.80 * rat + 0.20 * rev_conf

        final = (
            w.get("similarity",  0.25) * sim +
            w.get("budget",      0.10) * bud +
            w.get("rating",      0.20) * effective_rating +
            w.get("sentiment",   0.20) * sent +
            w.get("location",    0.20) * loc +
            w.get("facilities",  0.05) * fac
        ) * 100

        biz["recommendation_score"] = round(min(100, max(0, final)), 1)

    if sort_by == "distance":
        enriched.sort(
            key=lambda x: (
                x.get("distance_km") is None,
                x.get("distance_km") if x.get("distance_km") is not None else 9999.0,
                -x.get("recommendation_score", 0),
            )
        )
    elif sort_by == "rating":
        enriched.sort(
            key=lambda x: (x.get("rating", 0), x.get("review_count", 0), x.get("recommendation_score", 0)),
            reverse=True,
        )
    elif sort_by == "reviews":
        enriched.sort(
            key=lambda x: (x.get("sentiment_score", 0), x.get("review_count", 0), x.get("rating", 0)),
            reverse=True,
        )
    else:
        enriched.sort(key=lambda x: x.get("recommendation_score", 0), reverse=True)

    final_results = enriched[:top_n]

    # ------------------------------------------------------------------
    # Step 7: Generate explainable AI reasons
    # ------------------------------------------------------------------
    try:
        final_results = generate_batch_explanations(final_results, parsed)
    except Exception as e:
        logger.warning(f"Explanation generation failed: {e}")
        for biz in final_results:
            biz.setdefault("explanation", {
                "main_explanation": f"{biz.get('name', 'This business')} matches your search.",
                "positives": [],
                "concerns": [],
                "match_breakdown": {},
                "recommendation_score": biz.get("recommendation_score", 0),
            })

    # ------------------------------------------------------------------
    # Step 8: Save search history for logged-in users
    # ------------------------------------------------------------------
    if user_id:
        try:
            save_search_history(
                user_id=user_id,
                query=query,
                parsed_filters=parsed.to_dict(),
                results_count=len(final_results),
            )
        except Exception as e:
            logger.warning(f"Could not save search history: {e}")

    # ------------------------------------------------------------------
    # Step 9: Return
    # ------------------------------------------------------------------
    return {
        "results": final_results,
        "parsed_query": parsed.to_dict(),
        "warnings": warnings,
        "total_found": len(final_results),
        "query_text": query,
        "reference_location": {
            "city": parsed.city,
            "area": parsed.area,
            "lat": user_lat,
            "lon": user_lon,
        },
    }


def structured_search(
    category: Optional[str] = None,
    city: Optional[str] = None,
    area: Optional[str] = None,
    min_rating: float = 0.0,
    max_price: Optional[float] = None,
    facilities: Optional[List[str]] = None,
    keyword: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Filter-based business search without NLP (used by Discover page).
    Returns list of business dicts matching all supplied filters.
    """
    from database.models import Business

    try:
        with get_db() as db:
            q = db.query(Business).filter(Business.is_active == True)

            if category and category not in ("All", "All Categories"):
                q = q.filter(Business.category == category)
            if city and city not in ("All", "All Cities"):
                q = q.filter(Business.city == city)
            if area:
                q = q.filter(Business.area.ilike(f"%{area}%"))
            if min_rating > 0:
                q = q.filter(Business.rating >= min_rating)
            if max_price is not None:
                q = q.filter(Business.price_min <= max_price)
            if keyword:
                kw = f"%{keyword}%"
                from sqlalchemy import or_
                q = q.filter(or_(
                    Business.name.ilike(kw),
                    Business.description.ilike(kw),
                    Business.area.ilike(kw),
                    Business.services.ilike(kw),
                ))

            records = q.limit(limit).all()

            results = []
            for b in records:
                biz = {
                    "id": b.id, "name": b.name, "category": b.category or "",
                    "city": b.city or "", "area": b.area or "",
                    "address": b.address or "", "latitude": b.latitude,
                    "longitude": b.longitude, "rating": float(b.rating or 0),
                    "review_count": int(b.review_count or 0),
                    "price_range": b.price_range or "",
                    "price_min": float(b.price_min or 0),
                    "price_max": float(b.price_max or 9999),
                    "facilities": b.facilities or "", "services": b.services or "",
                    "opening_hours": b.opening_hours or "",
                    "description": b.description or "",
                }
                # Apply facilities filter
                if facilities:
                    biz_fac = [f.strip().lower() for f in (b.facilities or "").split(",")]
                    if not all(f.lower() in biz_fac for f in facilities):
                        continue
                results.append(biz)

            return results
    except Exception as e:
        logger.error(f"structured_search error: {e}")
        return []


def save_search_history(
    user_id: int,
    query: str,
    parsed_filters: Optional[Dict[str, Any]] = None,
    results_count: int = 0,
    session: Optional[Session] = None,
    SearchHistoryModel=None,
) -> bool:
    """
    Log a search query executed by an authenticated user.
    """
    if not user_id or not query:
        return False

    ShCls = SearchHistoryModel or SearchHistory
    filters_json = json.dumps(parsed_filters) if parsed_filters else None

    def _save(db_session: Session):
        entry = ShCls(
            user_id=user_id,
            query=query.strip(),
            parsed_filters=filters_json,
            results_count=results_count,
            created_at=datetime.utcnow(),
        )
        db_session.add(entry)
        db_session.flush()
        return True

    try:
        if session:
            return _save(session)
        else:
            with get_db() as db:
                return _save(db)
    except Exception as e:
        logger.error(f"Failed to save search history: {e}")
        return False


def get_search_history(
    user_id: int,
    session: Optional[Session] = None,
    SearchHistoryModel=None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Fetch recent search history records for a given user.

    Returns list of dicts with:
    - id
    - query
    - category (extracted from parsed_filters)
    - city (extracted from parsed_filters)
    - results_count
    - timestamp (formatted string)
    - raw_timestamp (datetime)
    - parsed_filters (dict)
    """
    if not user_id:
        return []

    ShCls = SearchHistoryModel or SearchHistory

    def _get(db_session: Session):
        records = (
            db_session.query(ShCls)
            .filter(ShCls.user_id == user_id)
            .order_by(ShCls.created_at.desc())
            .limit(limit)
            .all()
        )
        results = []
        for r in records:
            filters = {}
            if r.parsed_filters:
                try:
                    filters = json.loads(r.parsed_filters)
                except Exception:
                    filters = {}

            category = filters.get("category", "") or ""
            city = filters.get("city", "") or ""

            results.append({
                "id": r.id,
                "query": r.query,
                "category": category if category else "All Categories",
                "city": city if city else "All Cities",
                "results_count": r.results_count,
                "timestamp": r.created_at.strftime("%b %d, %Y %H:%M") if r.created_at else "N/A",
                "created_at": r.created_at,
                "parsed_filters": filters,
            })
        return results

    if session:
        return _get(session)
    else:
        with get_db() as db:
            return _get(db)


def clear_search_history(
    user_id: int,
    session: Optional[Session] = None,
    SearchHistoryModel=None,
) -> bool:
    """
    Delete all search history records for a given user.
    """
    if not user_id:
        return False

    ShCls = SearchHistoryModel or SearchHistory

    def _clear(db_session: Session):
        deleted = (
            db_session.query(ShCls)
            .filter(ShCls.user_id == user_id)
            .delete(synchronize_session=False)
        )
        # Commit explicitly: when the caller passes its own session (as the
        # Search History page does) nothing else commits it, and closing the
        # session would silently roll the delete back.
        db_session.commit()
        return deleted >= 0

    try:
        if session:
            return _clear(session)
        else:
            with get_db() as db:
                return _clear(db)
    except Exception as e:
        logger.error(f"Error clearing search history for user {user_id}: {e}")
        return False


def get_popular_searches(
    session: Optional[Session] = None,
    SearchHistoryModel=None,
    limit: int = 10,
) -> List[Dict[str, Any]]:
    """
    Aggregate the most frequently searched terms across all users (anonymized).

    Returns list of dicts: [{'query': str, 'count': int}, ...]
    """
    ShCls = SearchHistoryModel or SearchHistory

    def _popular(db_session: Session):
        rows = (
            db_session.query(
                func.lower(ShCls.query).label("clean_q"),
                func.count(ShCls.id).label("cnt")
            )
            .group_by("clean_q")
            .order_by(func.count(ShCls.id).desc())
            .limit(limit)
            .all()
        )
        return [{"query": r[0].title(), "count": r[1]} for r in rows if r[0]]

    try:
        if session:
            return _popular(session)
        else:
            with get_db() as db:
                return _popular(db)
    except Exception as e:
        logger.error(f"Error retrieving popular searches: {e}")
        return []


def get_trending_categories(
    session: Optional[Session] = None,
    SearchHistoryModel=None,
    limit: int = 10,
) -> Dict[str, int]:
    """
    Aggregate categories most frequently detected in search queries.

    Returns dict mapping category -> count.
    """
    ShCls = SearchHistoryModel or SearchHistory

    def _trending(db_session: Session):
        records = (
            db_session.query(ShCls.parsed_filters)
            .filter(ShCls.parsed_filters != None)
            .all()
        )
        cat_counter = Counter()
        for rec in records:
            if rec[0]:
                try:
                    data = json.loads(rec[0])
                    cat = data.get("category")
                    if cat and cat != "All Categories":
                        cat_counter[cat] += 1
                except Exception:
                    pass
        return dict(cat_counter.most_common(limit))

    try:
        if session:
            return _trending(session)
        else:
            with get_db() as db:
                return _trending(db)
    except Exception as e:
        logger.error(f"Error retrieving trending categories: {e}")
        return {}
