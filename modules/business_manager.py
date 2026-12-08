"""
modules/business_manager.py - Business and Review Management Module
===================================================================
Provides complete CRUD operations, review management with automated sentiment
analysis, CSV import/export capabilities, advanced filtering, and analytics
for the LocalLens application.
"""

import os
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Any

import pandas as pd
from sqlalchemy import func, or_

from database.db import get_db
from database.models import Business, Review, AdminLog
from modules.sentiment_analysis import analyze_single_review

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Serialization & Conversion Helpers
# ---------------------------------------------------------------------------

def _business_to_dict(b: Business) -> Dict[str, Any]:
    """Convert a SQLAlchemy Business model instance into a standard dictionary."""
    if b is None:
        return {}
    return {
        "id": b.id,
        "name": b.name,
        "category": b.category,
        "city": b.city,
        "area": b.area,
        "address": b.address,
        "latitude": b.latitude,
        "longitude": b.longitude,
        "rating": round(float(b.rating), 2) if b.rating is not None else 0.0,
        "review_count": int(b.review_count) if b.review_count is not None else 0,
        "price_range": b.price_range,
        "price_min": b.price_min,
        "price_max": b.price_max,
        "facilities": b.facilities,
        "services": b.services,
        "opening_hours": b.opening_hours,
        "description": b.description,
        "is_active": b.is_active,
        "created_at": b.created_at.isoformat() if b.created_at else None,
        "updated_at": b.updated_at.isoformat() if b.updated_at else None,
    }


def _review_to_dict(r: Review) -> Dict[str, Any]:
    """Convert a SQLAlchemy Review model instance into a standard dictionary."""
    if r is None:
        return {}
    return {
        "id": r.id,
        "business_id": r.business_id,
        "user_id": r.user_id,
        "reviewer_name": r.reviewer_name,
        "rating": round(float(r.rating), 1) if r.rating is not None else 0.0,
        "review_text": r.review_text,
        "sentiment_label": r.sentiment_label,
        "sentiment_score": round(float(r.sentiment_score), 4) if r.sentiment_score is not None else None,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def _clean_str(val: Any) -> Optional[str]:
    """Helper to sanitize string values from dataframe or dict."""
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _clean_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Helper to sanitize float values."""
    if pd.isna(val) or val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _clean_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    """Helper to sanitize integer values."""
    if pd.isna(val) or val is None:
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Business CRUD Operations
# ---------------------------------------------------------------------------

def add_business(business_data: Dict[str, Any], admin_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Validate input data and add a new Business record to the database.

    Args:
        business_data: Dictionary containing business attributes.
                       Required fields: 'name', 'category', 'city'.
        admin_id: Optional admin ID performing this operation for audit logging.

    Returns:
        Dict with keys:
            - success (bool)
            - business_id (int, optional)
            - message (str)
    """
    name = _clean_str(business_data.get("name"))
    category = _clean_str(business_data.get("category"))
    city = _clean_str(business_data.get("city"))

    if not name or not category or not city:
        return {
            "success": False,
            "message": "Validation failed: 'name', 'category', and 'city' are required fields.",
        }

    try:
        with get_db() as db:
            # Check for duplicate business by name and city (case-insensitive)
            duplicate = (
                db.query(Business)
                .filter(
                    Business.name.ilike(name),
                    Business.city.ilike(city),
                )
                .first()
            )
            if duplicate:
                return {
                    "success": False,
                    "message": f"A business named '{name}' in city '{city}' already exists (ID: {duplicate.id}).",
                }

            now = datetime.utcnow()
            business = Business(
                name=name,
                category=category,
                city=city,
                area=_clean_str(business_data.get("area")),
                address=_clean_str(business_data.get("address")),
                latitude=_clean_float(business_data.get("latitude")),
                longitude=_clean_float(business_data.get("longitude")),
                rating=_clean_float(business_data.get("rating"), 0.0),
                review_count=_clean_int(business_data.get("review_count"), 0),
                price_range=_clean_str(business_data.get("price_range")),
                price_min=_clean_int(business_data.get("price_min")),
                price_max=_clean_int(business_data.get("price_max")),
                facilities=_clean_str(business_data.get("facilities")),
                services=_clean_str(business_data.get("services")),
                opening_hours=_clean_str(business_data.get("opening_hours")),
                description=_clean_str(business_data.get("description")),
                is_active=bool(business_data.get("is_active", True)),
                created_at=now,
                updated_at=now,
            )
            db.add(business)
            db.flush()
            business_id = business.id

            if admin_id:
                log = AdminLog(
                    admin_id=admin_id,
                    action="add_business",
                    details=f"Added business '{name}' in {city} (ID: {business_id})",
                    created_at=now,
                )
                db.add(log)

        logger.info(f"Business created successfully: ID {business_id} ('{name}', '{city}')")
        return {
            "success": True,
            "business_id": business_id,
            "message": f"Business '{name}' created successfully.",
        }

    except Exception as e:
        logger.error(f"Error adding business '{name}': {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Failed to create business: {e}",
        }


def get_all_businesses(active_only: bool = True) -> List[Dict[str, Any]]:
    """
    Retrieve all businesses from the database as a list of dictionaries.

    Args:
        active_only: If True, only returns businesses where is_active=True.

    Returns:
        List of business dictionaries.
    """
    try:
        with get_db() as db:
            query = db.query(Business)
            if active_only:
                query = query.filter(Business.is_active == True)
            businesses = query.order_by(Business.name.asc()).all()
            return [_business_to_dict(b) for b in businesses]
    except Exception as e:
        logger.error(f"Error fetching businesses: {e}", exc_info=True)
        return []


def get_business_by_id(business_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve details for a single business by its primary key ID.

    Args:
        business_id: Primary key of the business.

    Returns:
        Business dictionary or None if not found.
    """
    try:
        with get_db() as db:
            business = db.query(Business).filter(Business.id == business_id).first()
            return _business_to_dict(business) if business else None
    except Exception as e:
        logger.error(f"Error fetching business by ID {business_id}: {e}", exc_info=True)
        return None


def update_business(
    business_id: int,
    updates: Dict[str, Any],
    admin_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Update attributes of an existing business entity.

    Args:
        business_id: Primary key of the business to update.
        updates: Dictionary of field names and new values.
        admin_id: Optional admin ID performing the update.

    Returns:
        Dict with keys:
            - success (bool)
            - message (str)
    """
    if not updates:
        return {"success": False, "message": "No update fields provided."}

    updatable_fields = {
        "name", "category", "city", "area", "address",
        "latitude", "longitude", "rating", "review_count",
        "price_range", "price_min", "price_max", "facilities",
        "services", "opening_hours", "description", "is_active",
    }

    try:
        with get_db() as db:
            business = db.query(Business).filter(Business.id == business_id).first()
            if not business:
                return {
                    "success": False,
                    "message": f"Business with ID {business_id} not found.",
                }

            changed_fields = []
            for field, val in updates.items():
                if field in updatable_fields:
                    setattr(business, field, val)
                    changed_fields.append(field)

            business.updated_at = datetime.utcnow()

            if admin_id and changed_fields:
                log = AdminLog(
                    admin_id=admin_id,
                    action="update_business",
                    details=f"Updated business ID {business_id} ('{business.name}'). Fields: {', '.join(changed_fields)}",
                    created_at=datetime.utcnow(),
                )
                db.add(log)

        logger.info(f"Business ID {business_id} updated successfully: {changed_fields}")
        return {
            "success": True,
            "message": f"Business ID {business_id} updated successfully.",
        }

    except Exception as e:
        logger.error(f"Error updating business ID {business_id}: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Failed to update business: {e}",
        }


def delete_business(business_id: int, admin_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Soft delete a business by setting is_active = False.

    Args:
        business_id: Primary key of the business to deactivate.
        admin_id: Optional admin ID performing the deactivation.

    Returns:
        Dict with keys:
            - success (bool)
            - message (str)
    """
    try:
        with get_db() as db:
            business = db.query(Business).filter(Business.id == business_id).first()
            if not business:
                return {
                    "success": False,
                    "message": f"Business with ID {business_id} not found.",
                }

            business.is_active = False
            business.updated_at = datetime.utcnow()

            if admin_id:
                log = AdminLog(
                    admin_id=admin_id,
                    action="delete_business",
                    details=f"Deactivated business ID {business_id} ('{business.name}')",
                    created_at=datetime.utcnow(),
                )
                db.add(log)

        logger.info(f"Business ID {business_id} deactivated successfully.")
        return {
            "success": True,
            "message": f"Business '{business.name}' deactivated successfully.",
        }

    except Exception as e:
        logger.error(f"Error deactivating business ID {business_id}: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Failed to deactivate business: {e}",
        }


def search_businesses(
    query: Optional[str] = None,
    category: Optional[str] = None,
    city: Optional[str] = None,
    price_range: Optional[str] = None,
    min_rating: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Filter and search active businesses by any combination of fields.

    Args:
        query: General text search matching name, description, or area.
        category: Exact category filter (case-insensitive).
        city: Exact city filter (case-insensitive).
        price_range: Partial or full price tier matching string.
        min_rating: Minimum acceptable business rating (e.g. 4.0).

    Returns:
        List of matching business dictionaries.
    """
    try:
        with get_db() as db:
            query_obj = db.query(Business).filter(Business.is_active == True)

            if category:
                query_obj = query_obj.filter(Business.category.ilike(category.strip()))

            if city:
                query_obj = query_obj.filter(Business.city.ilike(city.strip()))

            if price_range:
                query_obj = query_obj.filter(Business.price_range.ilike(f"%{price_range.strip()}%"))

            if min_rating is not None:
                query_obj = query_obj.filter(Business.rating >= float(min_rating))

            if query and query.strip():
                clean_q = f"%{query.strip()}%"
                query_obj = query_obj.filter(
                    or_(
                        Business.name.ilike(clean_q),
                        Business.description.ilike(clean_q),
                        Business.area.ilike(clean_q),
                    )
                )

            results = query_obj.order_by(Business.rating.desc(), Business.review_count.desc()).all()
            return [_business_to_dict(b) for b in results]

    except Exception as e:
        logger.error(f"Error searching businesses: {e}", exc_info=True)
        return []


# ---------------------------------------------------------------------------
# CSV Import, Export & Validation
# ---------------------------------------------------------------------------

def validate_csv_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Verify that a DataFrame contains all required columns for business import.

    Required columns: 'name', 'category', 'city'.

    Args:
        df: Pandas DataFrame read from CSV.

    Returns:
        Tuple of (is_valid: bool, missing_columns: list of str).
    """
    required_columns = ["name", "category", "city"]
    existing_cols = [c.lower().strip() for c in df.columns]
    missing = [c for c in required_columns if c not in existing_cols]
    return (len(missing) == 0, missing)


def import_from_csv(csv_file_path: str, admin_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Batch import businesses from a CSV file.

    Validates schema, detects duplicates based on existing records (name + city),
    and creates new Business records.

    Args:
        csv_file_path: Absolute or relative file system path to the CSV file.
        admin_id: Optional admin ID performing the batch import.

    Returns:
        Dict with keys:
            - success (bool)
            - imported (int)
            - skipped (int)
            - errors (list of str)
    """
    path_obj = Path(csv_file_path)
    if not path_obj.exists():
        return {
            "success": False,
            "imported": 0,
            "skipped": 0,
            "errors": [f"CSV file not found at: {csv_file_path}"],
        }

    try:
        df = pd.read_csv(csv_file_path)
    except Exception as e:
        return {
            "success": False,
            "imported": 0,
            "skipped": 0,
            "errors": [f"Failed to read CSV file: {e}"],
        }

    is_valid, missing_cols = validate_csv_columns(df)
    if not is_valid:
        return {
            "success": False,
            "imported": 0,
            "skipped": 0,
            "errors": [f"CSV is missing mandatory columns: {', '.join(missing_cols)}"],
        }

    imported_count = 0
    skipped_count = 0
    errors = []

    try:
        with get_db() as db:
            # Query existing business (name, city) pairs to prevent duplicate inserts
            existing_tuples = set(
                db.query(func.lower(Business.name), func.lower(Business.city)).all()
            )
            # Normalize to set of (name, city)
            known_pairs = {(t[0].strip(), t[1].strip()) for t in existing_tuples if t[0] and t[1]}

            now = datetime.utcnow()

            for idx, row in df.iterrows():
                name = _clean_str(row.get("name"))
                category = _clean_str(row.get("category"))
                city = _clean_str(row.get("city"))

                if not name or not category or not city:
                    skipped_count += 1
                    errors.append(f"Row {idx + 1}: Skipped due to missing name, category, or city.")
                    continue

                pair = (name.lower(), city.lower())
                if pair in known_pairs:
                    skipped_count += 1
                    continue

                known_pairs.add(pair)

                business = Business(
                    name=name,
                    category=category,
                    city=city,
                    area=_clean_str(row.get("area")),
                    address=_clean_str(row.get("address")),
                    latitude=_clean_float(row.get("latitude")),
                    longitude=_clean_float(row.get("longitude")),
                    rating=_clean_float(row.get("rating"), 0.0),
                    review_count=_clean_int(row.get("review_count"), 0),
                    price_range=_clean_str(row.get("price_range")),
                    price_min=_clean_int(row.get("price_min")),
                    price_max=_clean_int(row.get("price_max")),
                    facilities=_clean_str(row.get("facilities")),
                    services=_clean_str(row.get("services")),
                    opening_hours=_clean_str(row.get("opening_hours")),
                    description=_clean_str(row.get("description")),
                    is_active=True,
                    created_at=now,
                    updated_at=now,
                )
                db.add(business)
                imported_count += 1

            if admin_id and imported_count > 0:
                log = AdminLog(
                    admin_id=admin_id,
                    action="import_from_csv",
                    details=f"Imported {imported_count} businesses from {path_obj.name} (skipped {skipped_count})",
                    created_at=now,
                )
                db.add(log)

        logger.info(f"CSV import completed: imported={imported_count}, skipped={skipped_count}")
        return {
            "success": True,
            "imported": imported_count,
            "skipped": skipped_count,
            "errors": errors,
        }

    except Exception as e:
        logger.error(f"Error during CSV import: {e}", exc_info=True)
        return {
            "success": False,
            "imported": imported_count,
            "skipped": skipped_count,
            "errors": [f"Database error during import: {e}"],
        }


def export_to_csv(output_path: str) -> str:
    """
    Export all active businesses to a CSV file.

    Args:
        output_path: File system path where CSV should be saved.

    Returns:
        Absolute path of the exported file.
    """
    businesses = get_all_businesses(active_only=True)
    df = pd.DataFrame(businesses)

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(out_file, index=False)
    logger.info(f"Exported {len(businesses)} businesses to {out_file}")
    return str(out_file)


# ---------------------------------------------------------------------------
# Reviews & Sentiment Management
# ---------------------------------------------------------------------------

def get_business_reviews(business_id: int) -> List[Dict[str, Any]]:
    """
    Retrieve all customer reviews for a given business ordered newest first.

    Args:
        business_id: Primary key of the business.

    Returns:
        List of review dictionaries.
    """
    try:
        with get_db() as db:
            reviews = (
                db.query(Review)
                .filter(Review.business_id == business_id)
                .order_by(Review.created_at.desc())
                .all()
            )
            return [_review_to_dict(r) for r in reviews]
    except Exception as e:
        logger.error(f"Error fetching reviews for business ID {business_id}: {e}", exc_info=True)
        return []


def add_review(
    business_id: int,
    reviewer_name: str,
    rating: float,
    review_text: str,
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Add a new customer review, automatically run sentiment analysis,
    and update the business's aggregate rating and review count.

    Args:
        business_id: Target business ID.
        reviewer_name: Name of reviewer or username.
        rating: Rating from 0.0 to 5.0.
        review_text: The review text written by customer.
        user_id: Optional user ID if submitted by authenticated user.

    Returns:
        Dict with keys:
            - success (bool)
            - review_id (int, optional)
            - sentiment_label (str, optional)
            - sentiment_score (float, optional)
            - message (str)
    """
    try:
        rating_val = float(rating)
    except (ValueError, TypeError):
        return {"success": False, "message": "Rating must be a valid numeric value."}

    if rating_val < 0.0 or rating_val > 5.0:
        return {"success": False, "message": "Rating must be between 0.0 and 5.0."}

    clean_name = (reviewer_name or "").strip() or "Anonymous"
    clean_text = (review_text or "").strip()

    if not clean_text:
        return {"success": False, "message": "Review text cannot be empty."}

    try:
        # Run sentiment analysis on review text
        sentiment_result = analyze_single_review(clean_text)
        sentiment_label = sentiment_result.get("label", "neutral")
        sentiment_score = sentiment_result.get("compound", 0.0)

        with get_db() as db:
            business = db.query(Business).filter(Business.id == business_id).first()
            if not business:
                return {
                    "success": False,
                    "message": f"Business with ID {business_id} does not exist.",
                }

            now = datetime.utcnow()
            review = Review(
                business_id=business_id,
                user_id=user_id,
                reviewer_name=clean_name,
                rating=rating_val,
                review_text=clean_text,
                sentiment_label=sentiment_label,
                sentiment_score=sentiment_score,
                created_at=now,
            )
            db.add(review)
            db.flush()
            review_id = review.id

            # Recalculate average rating and review count
            ratings = [
                r[0] for r in db.query(Review.rating).filter(Review.business_id == business_id).all()
            ]
            business.review_count = len(ratings)
            business.rating = round(sum(ratings) / len(ratings), 2) if ratings else 0.0
            business.updated_at = now

        logger.info(
            f"Review added for business {business_id} (rating: {rating_val}, sentiment: {sentiment_label})"
        )
        return {
            "success": True,
            "review_id": review_id,
            "sentiment_label": sentiment_label,
            "sentiment_score": sentiment_score,
            "message": "Review submitted successfully.",
        }

    except Exception as e:
        logger.error(f"Error adding review for business ID {business_id}: {e}", exc_info=True)
        return {
            "success": False,
            "message": f"Failed to submit review: {e}",
        }


def delete_review(review_id: int, admin_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Delete a review and recalculate the business's aggregate rating and review count.

    Args:
        review_id: Primary key of the review to delete.
        admin_id: Optional admin ID performing deletion.

    Returns:
        Dict with keys:
            - success (bool)
            - message (str)
    """
    try:
        with get_db() as db:
            review = db.query(Review).filter(Review.id == review_id).first()
            if not review:
                return {
                    "success": False,
                    "message": f"Review with ID {review_id} not found.",
                }

            business_id = review.business_id
            db.delete(review)
            db.flush()

            # Recalculate rating and review count for target business
            business = db.query(Business).filter(Business.id == business_id).first()
            if business:
                remaining_ratings = [
                    r[0] for r in db.query(Review.rating).filter(Review.business_id == business_id).all()
                ]
                business.review_count = len(remaining_ratings)
                business.rating = (
                    round(sum(remaining_ratings) / len(remaining_ratings), 2)
                    if remaining_ratings else 0.0
                )
                business.updated_at = datetime.utcnow()

            if admin_id:
                log = AdminLog(
                    admin_id=admin_id,
                    action="delete_review",
                    details=f"Deleted review ID {review_id} for business ID {business_id}",
                    created_at=datetime.utcnow(),
                )
                db.add(log)

        logger.info(f"Review ID {review_id} deleted successfully.")
        return {"success": True, "message": "Review deleted successfully."}

    except Exception as e:
        logger.error(f"Error deleting review ID {review_id}: {e}", exc_info=True)
        return {"success": False, "message": f"Failed to delete review: {e}"}


# ---------------------------------------------------------------------------
# Business Analytics & Statistics
# ---------------------------------------------------------------------------

def get_business_statistics() -> Dict[str, Any]:
    """
    Compute aggregate platform statistics:
        - total_businesses: count of active businesses
        - businesses_by_category: dict mapping category -> count
        - businesses_by_city: dict mapping city -> count
        - average_rating: mean rating of all active businesses
        - total_reviews: total count of all reviews in database
        - top_rated_businesses: list of top 5 highest-rated businesses

    Returns:
        Dictionary with aggregated analytics.
    """
    try:
        with get_db() as db:
            # Active businesses count
            total_active = (
                db.query(func.count(Business.id))
                .filter(Business.is_active == True)
                .scalar() or 0
            )

            # Category distribution
            cat_rows = (
                db.query(Business.category, func.count(Business.id))
                .filter(Business.is_active == True)
                .group_by(Business.category)
                .order_by(func.count(Business.id).desc())
                .all()
            )
            by_category = {row[0]: row[1] for row in cat_rows if row[0]}

            # City distribution
            city_rows = (
                db.query(Business.city, func.count(Business.id))
                .filter(Business.is_active == True)
                .group_by(Business.city)
                .order_by(func.count(Business.id).desc())
                .all()
            )
            by_city = {row[0]: row[1] for row in city_rows if row[0]}

            # Mean rating across active businesses
            avg_rating_val = (
                db.query(func.avg(Business.rating))
                .filter(Business.is_active == True)
                .scalar() or 0.0
            )
            average_rating = round(float(avg_rating_val), 2)

            # Total reviews in database
            total_reviews = db.query(func.count(Review.id)).scalar() or 0

            # Top 5 highest-rated businesses
            top_records = (
                db.query(Business)
                .filter(Business.is_active == True)
                .order_by(Business.rating.desc(), Business.review_count.desc())
                .limit(5)
                .all()
            )
            top_rated = [_business_to_dict(b) for b in top_records]

            return {
                "total_businesses": total_active,
                "businesses_by_category": by_category,
                "businesses_by_city": by_city,
                "average_rating": average_rating,
                "total_reviews": total_reviews,
                "top_rated_businesses": top_rated,
            }

    except Exception as e:
        logger.error(f"Error computing business statistics: {e}", exc_info=True)
        return {
            "total_businesses": 0,
            "businesses_by_category": {},
            "businesses_by_city": {},
            "average_rating": 0.0,
            "total_reviews": 0,
            "top_rated_businesses": [],
        }
