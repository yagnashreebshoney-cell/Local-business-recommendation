"""
seed_data.py - Database Population from CSV Files
==================================================
This module reads the CSV files in data/ and populates the SQLite database
on first run. It also creates the default admin account.

Why do we seed from CSV?
- Keeps data management simple (edit CSV, re-seed)
- Makes the project demonstrable out-of-the-box
- Admin can replace or extend via the admin dashboard
"""

import os
import logging
import pandas as pd
from datetime import datetime, timedelta
import random

logger = logging.getLogger(__name__)

# Resolve paths relative to this file
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUSINESSES_CSV = os.path.join(BASE_DIR, "data", "businesses.csv")
REVIEWS_CSV    = os.path.join(BASE_DIR, "data", "reviews.csv")
DATASET_VERSION_FILE = os.path.join(BASE_DIR, "data", ".dataset_version")
DATASET_VERSION = "v2_gmaps_accurate_124"


def _needs_dataset_refresh(session, models) -> bool:
    """Detect whether the existing DB holds an older dataset that should be refreshed."""
    existing_count = session.query(models.Business).count()
    if existing_count == 0:
        return False

    # Check if legacy OSM placeholder records exist
    has_legacy = (
        session.query(models.Business)
        .filter(models.Business.area.in_(["Bangalore Central", "Mumbai Central"]))
        .first()
        is not None
    )
    if has_legacy:
        return True

    if os.path.exists(DATASET_VERSION_FILE):
        try:
            with open(DATASET_VERSION_FILE, "r", encoding="utf-8") as f:
                if f.read().strip() == DATASET_VERSION:
                    return False
        except Exception:
            pass
        return True

    # If businesses exist and match current CSV count closely without legacy rows, mark synced
    return False


def _mark_dataset_synced():
    try:
        os.makedirs(os.path.dirname(DATASET_VERSION_FILE), exist_ok=True)
        with open(DATASET_VERSION_FILE, "w", encoding="utf-8") as f:
            f.write(DATASET_VERSION)
    except Exception as e:
        logger.warning(f"Could not write dataset version marker: {e}")


def seed_database(session, models) -> dict:
    """
    Seed the database with businesses and reviews from CSV files.
    Skips if data already exists. Also ensures default admin is created.

    Args:
        session: SQLAlchemy session.
        models: Module containing ORM model classes.

    Returns:
        Dict with seeding summary: businesses_added, reviews_added, etc.
    """
    summary = {
        "businesses_added": 0,
        "reviews_added": 0,
        "admin_created": False,
        "errors": [],
    }

    # --- Create default admin ---
    try:
        from modules.authentication import ensure_admin_exists
        ensure_admin_exists()
        summary["admin_created"] = True
    except Exception as e:
        logger.warning(f"Could not create admin: {e}")
        # Create admin directly if import fails
        try:
            import bcrypt
            from config import ADMIN_USERNAME, ADMIN_PASSWORD, ADMIN_EMAIL
            existing = session.query(models.User).filter_by(username=ADMIN_USERNAME).first()
            if not existing:
                pw_hash = bcrypt.hashpw(ADMIN_PASSWORD.encode(), bcrypt.gensalt()).decode()
                admin = models.User(
                    username=ADMIN_USERNAME,
                    email=ADMIN_EMAIL,
                    password_hash=pw_hash,
                    role="admin",
                    is_active=True,
                    created_at=datetime.utcnow(),
                )
                session.add(admin)
                session.commit()
                summary["admin_created"] = True
        except Exception as e2:
            summary["errors"].append(f"Admin creation failed: {e2}")

    # --- Refresh businesses/reviews if upgrading from an older dataset ---
    try:
        if _needs_dataset_refresh(session, models):
            logger.info("Detected outdated dataset in DB. Refreshing businesses and reviews from CSV...")
            session.query(models.Review).delete(synchronize_session=False)
            session.query(models.Favourite).delete(synchronize_session=False)
            session.query(models.UserFeedback).delete(synchronize_session=False)
            session.query(models.Business).delete(synchronize_session=False)
            session.commit()
    except Exception as e:
        session.rollback()
        logger.warning(f"Dataset refresh check failed: {e}")

    # --- Seed businesses ---
    existing_count = session.query(models.Business).count()
    if existing_count > 0:
        logger.info(f"Database already has {existing_count} businesses. Skipping business seed.")
    else:
        try:
            businesses_added = _seed_businesses(session, models)
            summary["businesses_added"] = businesses_added
        except Exception as e:
            logger.error(f"Business seeding failed: {e}")
            summary["errors"].append(f"Business seeding error: {e}")

    # --- Seed reviews ---
    existing_reviews = session.query(models.Review).count()
    if existing_reviews > 0:
        logger.info(f"Database already has {existing_reviews} reviews. Skipping review seed.")
    else:
        try:
            reviews_added = _seed_reviews(session, models)
            summary["reviews_added"] = reviews_added
        except Exception as e:
            logger.error(f"Review seeding failed: {e}")
            summary["errors"].append(f"Review seeding error: {e}")

    if session.query(models.Business).count() > 0:
        _mark_dataset_synced()

    logger.info(f"Seeding complete: {summary}")
    return summary


def _seed_businesses(session, models) -> int:
    """Read businesses.csv and insert all records into the DB."""
    if not os.path.exists(BUSINESSES_CSV):
        logger.warning(f"businesses.csv not found at {BUSINESSES_CSV}")
        return 0

    try:
        df = pd.read_csv(BUSINESSES_CSV)
    except Exception as e:
        logger.error(f"Could not read businesses.csv: {e}")
        return 0

    added = 0
    for _, row in df.iterrows():
        try:
            # Skip duplicates by name + city
            existing = session.query(models.Business).filter_by(
                name=str(row.get("name", "")).strip(),
                city=str(row.get("city", "")).strip(),
            ).first()
            if existing:
                continue

            business = models.Business(
                name=str(row.get("name", "")).strip(),
                category=str(row.get("category", "")).strip(),
                city=str(row.get("city", "")).strip(),
                area=str(row.get("area", "")).strip() if pd.notna(row.get("area")) else "",
                address=str(row.get("address", "")).strip() if pd.notna(row.get("address")) else "",
                latitude=float(row["latitude"]) if pd.notna(row.get("latitude")) else None,
                longitude=float(row["longitude"]) if pd.notna(row.get("longitude")) else None,
                rating=float(row["rating"]) if pd.notna(row.get("rating")) else 3.5,
                review_count=int(row["review_count"]) if pd.notna(row.get("review_count")) else 0,
                price_range=str(row.get("price_range", "")).strip() if pd.notna(row.get("price_range")) else "",
                price_min=int(row["price_min"]) if pd.notna(row.get("price_min")) else 0,
                price_max=int(row["price_max"]) if pd.notna(row.get("price_max")) else 1000,
                facilities=str(row.get("facilities", "")).strip() if pd.notna(row.get("facilities")) else "",
                services=str(row.get("services", "")).strip() if pd.notna(row.get("services")) else "",
                opening_hours=str(row.get("opening_hours", "")).strip() if pd.notna(row.get("opening_hours")) else "",
                description=str(row.get("description", "")).strip() if pd.notna(row.get("description")) else "",
                is_active=True,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            session.add(business)
            added += 1
        except Exception as e:
            logger.warning(f"Skipping business row due to error: {e} | Row: {row.get('name')}")
            continue

    try:
        session.commit()
        logger.info(f"Seeded {added} businesses.")
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to commit businesses: {e}")
        return 0

    return added


def _seed_reviews(session, models) -> int:
    """Read reviews.csv and insert all records into the DB."""
    if not os.path.exists(REVIEWS_CSV):
        logger.warning(f"reviews.csv not found at {REVIEWS_CSV}")
        return 0

    try:
        df = pd.read_csv(REVIEWS_CSV)
    except Exception as e:
        logger.error(f"Could not read reviews.csv: {e}")
        return 0

    # Build a set of valid business IDs from DB
    valid_ids = {b.id for b in session.query(models.Business).all()}
    # Also map CSV business_id -> DB id by name if needed
    # (In case CSV ids don't match DB auto-increment ids, we map by position)
    all_businesses = session.query(models.Business).order_by(models.Business.id).all()
    csv_id_to_db_id = {i + 1: b.id for i, b in enumerate(all_businesses)}

    added = 0
    try:
        from modules.sentiment_analysis import analyze_single_review
    except Exception:
        analyze_single_review = None

    for _, row in df.iterrows():
        try:
            csv_bid = int(row.get("business_id", 0))
            # Map CSV sequential ID to actual DB ID
            db_bid = csv_id_to_db_id.get(csv_bid, csv_bid)

            if db_bid not in valid_ids:
                continue

            review_text = str(row.get("review_text", "")).strip() if pd.notna(row.get("review_text")) else ""

            # Auto-analyze sentiment
            sentiment_label = "neutral"
            sentiment_score = 0.0
            if analyze_single_review and review_text:
                result = analyze_single_review(review_text)
                sentiment_label = result.get("label", "neutral")
                sentiment_score = result.get("compound", 0.0)

            # Parse created_at
            created_at_str = row.get("created_at", "")
            try:
                created_at = datetime.strptime(str(created_at_str), "%Y-%m-%d %H:%M:%S")
            except Exception:
                created_at = datetime.utcnow() - timedelta(days=random.randint(1, 365))

            review = models.Review(
                business_id=db_bid,
                reviewer_name=str(row.get("reviewer_name", "Anonymous")).strip(),
                rating=float(row["rating"]) if pd.notna(row.get("rating")) else 3.0,
                review_text=review_text,
                sentiment_label=sentiment_label,
                sentiment_score=sentiment_score,
                created_at=created_at,
            )
            session.add(review)
            added += 1
        except Exception as e:
            logger.warning(f"Skipping review row: {e}")
            continue

    try:
        session.commit()
        logger.info(f"Seeded {added} reviews.")
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to commit reviews: {e}")
        return 0

    return added


def reset_database(session, engine, models) -> bool:
    """
    Drop all tables and recreate them. Used for clean resets.
    WARNING: This deletes all data.

    Args:
        session: SQLAlchemy session.
        engine: SQLAlchemy engine.
        models: Module with model classes and Base.

    Returns:
        True if successful.
    """
    try:
        models.Base.metadata.drop_all(engine)
        models.Base.metadata.create_all(engine)
        logger.info("Database reset complete.")
        return True
    except Exception as e:
        logger.error(f"Database reset failed: {e}")
        return False
