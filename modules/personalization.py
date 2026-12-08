"""
personalization.py - User Personalization, Favourites & Preference Management
=============================================================================
Manages user bookmarks/favourites, personalized search preferences, and feedback.
"""

import logging
from typing import Optional, List, Dict, Any
from datetime import datetime

from database.db import get_db, SessionLocal
from database import models
from database.models import Favourite, UserPreference, Business, UserFeedback

logger = logging.getLogger(__name__)


def is_favourite(user_id: Optional[int], business_id: int, session=None) -> bool:
    """
    Check if a business is currently bookmarked as favourite by the user.

    Args:
        user_id: User's primary key ID (returns False if None).
        business_id: Business primary key ID.
        session: Optional active SQLAlchemy session.

    Returns:
        bool: True if business is favourited, False otherwise.
    """
    if not user_id or not business_id:
        return False

    def _check(sess):
        fav = (
            sess.query(Favourite)
            .filter(Favourite.user_id == user_id, Favourite.business_id == business_id)
            .first()
        )
        return fav is not None

    try:
        if session is not None:
            return _check(session)
        with get_db() as sess:
            return _check(sess)
    except Exception as e:
        logger.error(f"Error checking favourite status: {e}")
        return False


def add_favourite(
    user_id: Optional[int],
    business_id: int,
    session=None,
    FavouriteModel=None,
) -> Dict[str, Any]:
    """
    Add a business to the user's favourites list.

    Args:
        user_id: User's primary key ID.
        business_id: Business primary key ID.
        session: Optional active SQLAlchemy session.
        FavouriteModel: Optional model class override.

    Returns:
        dict: {"success": bool, "message": str}
    """
    if not user_id:
        return {
            "success": False,
            "message": "Please log in to save businesses to your favourites.",
        }

    if not business_id:
        return {
            "success": False,
            "message": "Invalid business specified.",
        }

    FavCls = FavouriteModel or Favourite

    def _execute(sess):
        existing = (
            sess.query(FavCls)
            .filter(FavCls.user_id == user_id, FavCls.business_id == business_id)
            .first()
        )
        if existing:
            return {
                "success": True,
                "already_favourite": True,
                "message": "Business is already in your favourites.",
            }

        new_fav = FavCls(
            user_id=user_id,
            business_id=business_id,
            created_at=datetime.utcnow(),
        )
        sess.add(new_fav)
        return {
            "success": True,
            "already_favourite": False,
            "message": "Added to favourites successfully!",
        }

    try:
        if session is not None:
            res = _execute(session)
            session.commit()
            return res
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error adding favourite for user {user_id}, business {business_id}: {e}")
        return {
            "success": False,
            "message": f"Failed to add favourite: {e}",
        }


def remove_favourite(
    user_id: Optional[int],
    business_id: int,
    session=None,
    FavouriteModel=None,
) -> Dict[str, Any]:
    """
    Remove a business from the user's favourites.

    Args:
        user_id: User's primary key ID.
        business_id: Business primary key ID.
        session: Optional active SQLAlchemy session.
        FavouriteModel: Optional model class override.

    Returns:
        dict: {"success": bool, "message": str}
    """
    if not user_id:
        return {"success": False, "message": "User not logged in."}

    FavCls = FavouriteModel or Favourite

    def _execute(sess):
        fav = (
            sess.query(FavCls)
            .filter(FavCls.user_id == user_id, FavCls.business_id == business_id)
            .first()
        )
        if fav:
            sess.delete(fav)
            return {"success": True, "message": "Removed from favourites."}
        return {"success": False, "message": "Business was not in favourites."}

    try:
        if session is not None:
            res = _execute(session)
            session.commit()
            return res
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error removing favourite: {e}")
        return {"success": False, "message": f"Failed to remove favourite: {e}"}


def get_favourites(
    user_id: Optional[int],
    session=None,
    FavouriteModel=None,
    BusinessModel=None,
) -> List[Dict[str, Any]]:
    """
    Retrieve all businesses bookmarked by the user formatted with metadata.

    Args:
        user_id: User's primary key ID.
        session: Optional active SQLAlchemy session.
        FavouriteModel: Optional Favourite model class.
        BusinessModel: Optional Business model class.

    Returns:
        List of business dictionaries with saved_at date.
    """
    if not user_id:
        return []

    FavCls = FavouriteModel or Favourite
    BizCls = BusinessModel or Business

    def _execute(sess):
        rows = (
            sess.query(BizCls, FavCls.created_at)
            .join(FavCls, FavCls.business_id == BizCls.id)
            .filter(FavCls.user_id == user_id, BizCls.is_active == True)
            .order_by(FavCls.created_at.desc())
            .all()
        )
        results = []
        for b, created_at in rows:
            results.append({
                "id": b.id,
                "name": b.name,
                "category": b.category,
                "city": b.city,
                "area": b.area or "",
                "address": b.address or "",
                "latitude": b.latitude,
                "longitude": b.longitude,
                "rating": float(b.rating) if b.rating is not None else 0.0,
                "review_count": int(b.review_count) if b.review_count is not None else 0,
                "price_range": b.price_range or "Not specified",
                "price_min": b.price_min,
                "price_max": b.price_max,
                "facilities": b.facilities or "",
                "services": b.services or "",
                "opening_hours": b.opening_hours or "",
                "description": b.description or "",
                "saved_at": created_at.strftime("%b %d, %Y") if created_at else "Recently",
            })
        return results

    try:
        if session is not None:
            return _execute(session)
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error getting user favourites: {e}")
        return []


def get_user_favourites(user_id: Optional[int], session=None) -> List[Dict[str, Any]]:
    """Convenience alias for get_favourites."""
    return get_favourites(user_id, session=session)


def get_user_preferences(
    user_id: Optional[int],
    session=None,
    UserPreferenceModel=None,
) -> Dict[str, Any]:
    """
    Fetch stored personalization preferences for a user.

    Returns:
        Dict with keys: categories, cities, budget_min, budget_max, facilities.
    """
    defaults = {
        "categories": [],
        "cities": [],
        "budget_min": 0,
        "budget_max": 2000,
        "facilities": [],
    }

    if not user_id:
        return defaults

    PrefCls = UserPreferenceModel or UserPreference

    def _execute(sess):
        pref = sess.query(PrefCls).filter(PrefCls.user_id == user_id).first()
        if not pref:
            return defaults

        cats = [c.strip() for c in pref.preferred_categories.split(",") if c.strip()] if pref.preferred_categories else []
        cities = [c.strip() for c in pref.preferred_locations.split(",") if c.strip()] if pref.preferred_locations else []
        facs = [f.strip() for f in pref.preferred_facilities.split(",") if f.strip()] if pref.preferred_facilities else []

        return {
            "categories": cats,
            "cities": cities,
            "budget_min": pref.budget_min or 0,
            "budget_max": pref.budget_max or 2000,
            "facilities": facs,
        }

    try:
        if session is not None:
            return _execute(session)
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error fetching user preferences: {e}")
        return defaults


def save_user_preferences(
    user_id: Optional[int],
    preferences: Dict[str, Any],
    session=None,
    UserPreferenceModel=None,
) -> Dict[str, Any]:
    """
    Save or update user personalization preferences.

    Args:
        user_id: User's primary key ID.
        preferences: Dict containing categories, cities, budget_min, budget_max, facilities.
        session: Active SQLAlchemy session.
        UserPreferenceModel: Optional model class override.

    Returns:
        dict: {"success": bool, "message": str}
    """
    if not user_id:
        return {"success": False, "message": "User not authenticated."}

    PrefCls = UserPreferenceModel or UserPreference

    cats_str = ", ".join(preferences.get("categories", []))
    cities_str = ", ".join(preferences.get("cities", []))
    facs_str = ", ".join(preferences.get("facilities", []))
    b_min = preferences.get("budget_min")
    b_max = preferences.get("budget_max")

    def _execute(sess):
        pref = sess.query(PrefCls).filter(PrefCls.user_id == user_id).first()
        if pref:
            pref.preferred_categories = cats_str
            pref.preferred_locations = cities_str
            pref.preferred_facilities = facs_str
            pref.budget_min = b_min
            pref.budget_max = b_max
            pref.updated_at = datetime.utcnow()
        else:
            pref = PrefCls(
                user_id=user_id,
                preferred_categories=cats_str,
                preferred_locations=cities_str,
                preferred_facilities=facs_str,
                budget_min=b_min,
                budget_max=b_max,
                updated_at=datetime.utcnow(),
            )
            sess.add(pref)
        return {"success": True, "message": "Preferences saved successfully!"}

    try:
        if session is not None:
            res = _execute(session)
            session.commit()
            return res
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error saving user preferences: {e}")
        return {"success": False, "message": f"Database error: {e}"}


def get_user_feedback_history(
    user_id: Optional[int],
    session=None,
    UserFeedbackModel=None,
    BusinessModel=None,
) -> List[Dict[str, Any]]:
    """
    Retrieve user interaction and feedback history.

    Returns:
        List of dicts with business_name, category, city, feedback_type, rating, comment, date.
    """
    if not user_id:
        return []

    FbCls = UserFeedbackModel or UserFeedback
    BizCls = BusinessModel or Business

    def _execute(sess):
        rows = (
            sess.query(FbCls, BizCls)
            .outerjoin(BizCls, BizCls.id == FbCls.business_id)
            .filter(FbCls.user_id == user_id)
            .order_by(FbCls.created_at.desc())
            .all()
        )
        results = []
        for fb, b in rows:
            results.append({
                "business_name": b.name if b else "General Recommendation",
                "category": b.category if b else "—",
                "city": b.city if b else "—",
                "feedback_type": fb.feedback_type or "view",
                "rating": fb.rating,
                "comment": fb.comment or "",
                "date": fb.created_at.strftime("%b %d, %Y") if fb.created_at else "—",
            })
        return results

    try:
        if session is not None:
            return _execute(session)
        with get_db() as sess:
            return _execute(sess)
    except Exception as e:
        logger.error(f"Error fetching feedback history: {e}")
        return []


def get_personalized_query_defaults(user_id: Optional[int], session=None) -> Dict[str, Any]:
    """
    Retrieve personalization defaults for a given user from their stored preferences.

    Args:
        user_id: User's primary key ID.
        session: Optional active SQLAlchemy session.

    Returns:
        Dict with keys: category, city, budget_max, facilities.
    """
    prefs = get_user_preferences(user_id, session=session)
    return {
        "category": prefs["categories"][0] if prefs.get("categories") else None,
        "city": prefs["cities"][0] if prefs.get("cities") else None,
        "budget_max": prefs.get("budget_max"),
        "facilities": prefs.get("facilities", []),
    }
