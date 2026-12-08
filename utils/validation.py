"""
validation.py - Input and Data Validation Utilities
====================================================
Comprehensive validation routines for user inputs, authentication,
business entities, geospatial coordinates, pricing, and CSV datasets.
"""

import os
import re
import html
import logging
from typing import Tuple, List, Optional, Any
import pandas as pd

# Attempt to load categories from config, with fallback
try:
    from config import CATEGORIES, INDIAN_CITIES
except ImportError:
    CATEGORIES = [
        "Restaurants", "Cafes", "Gyms", "Hotels", "Salons",
        "Hospitals", "Pharmacies", "Supermarkets", "Electronics",
        "Clothing", "Bookstores", "Bakeries", "Cinemas", "Banks",
        "Petrol Stations"
    ]
    INDIAN_CITIES = [
        "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Ahmedabad",
        "Chennai", "Kolkata", "Surat", "Pune", "Jaipur",
        "Lucknow", "Kanpur", "Nagpur", "Indore", "Thane",
        "Bhopal", "Visakhapatnam", "Vadodara", "Coimbatore", "Chandigarh"
    ]

logger = logging.getLogger(__name__)

# Standard regular expression for RFC 5322 compliant email validation
EMAIL_REGEX = re.compile(
    r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+$"
)

# Username regex: 3 to 20 alphanumeric characters or underscores
USERNAME_REGEX = re.compile(r"^[a-zA-Z0-9_]{3,20}$")

# Geographic bounding box for India:
# Latitude range: approximately 6.0° N to 37.5° N
# Longitude range: approximately 68.0° E to 97.5° E
INDIA_LAT_MIN = 6.0
INDIA_LAT_MAX = 37.5
INDIA_LON_MIN = 68.0
INDIA_LON_MAX = 97.5


def validate_email(email: str) -> bool:
    """
    Validate email address format using regular expressions.

    Args:
        email: The email string to validate.

    Returns:
        bool: True if email is non-empty and conforms to standard format, False otherwise.
    """
    if not email or not isinstance(email, str):
        return False
    
    cleaned_email = email.strip()
    if len(cleaned_email) > 254:
        return False
        
    return bool(EMAIL_REGEX.match(cleaned_email))


def validate_password(password: str) -> Tuple[bool, str]:
    """
    Validate user password strength against standard security constraints.
    Rules: Minimum 6 characters, at least one letter, and at least one digit.

    Args:
        password: Raw password string.

    Returns:
        tuple: (is_valid: bool, message: str)
    """
    if not password or not isinstance(password, str):
        return False, "Password cannot be empty."

    if len(password) < 6:
        return False, "Password must be at least 6 characters long."

    if not re.search(r"[a-zA-Z]", password):
        return False, "Password must contain at least one letter."

    if not re.search(r"\d", password):
        return False, "Password must contain at least one digit."

    return True, "Password is valid."


def validate_username(username: str) -> Tuple[bool, str]:
    """
    Validate username format.
    Rules: 3-20 characters, alphanumeric characters and underscores only.

    Args:
        username: The username string to check.

    Returns:
        tuple: (is_valid: bool, message: str)
    """
    if not username or not isinstance(username, str):
        return False, "Username cannot be empty."

    cleaned_username = username.strip()

    if len(cleaned_username) < 3:
        return False, "Username must be at least 3 characters long."

    if len(cleaned_username) > 20:
        return False, "Username cannot exceed 20 characters."

    if not USERNAME_REGEX.match(cleaned_username):
        return False, "Username can only contain letters, numbers, and underscores."

    return True, "Username is valid."


def validate_rating(rating: Any) -> bool:
    """
    Validate that a given rating is a valid numerical float between 0.0 and 5.0.

    Args:
        rating: The rating value (can be float, int, or numeric string).

    Returns:
        bool: True if valid rating within [0.0, 5.0], False otherwise.
    """
    if rating is None:
        return False

    try:
        val = float(rating)
        return 0.0 <= val <= 5.0
    except (ValueError, TypeError):
        return False


def validate_coordinate(lat: float, lon: float) -> bool:
    """
    Validate geographical latitude and longitude coordinates.
    Checks whether coordinates fall within India's geographic bounding box:
    Latitude: 6.0 - 37.5, Longitude: 68.0 - 97.5.

    Args:
        lat: Latitude coordinate.
        lon: Longitude coordinate.

    Returns:
        bool: True if within India's bounds, False otherwise.
    """
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (ValueError, TypeError):
        return False

    return (INDIA_LAT_MIN <= lat_f <= INDIA_LAT_MAX) and (INDIA_LON_MIN <= lon_f <= INDIA_LON_MAX)


def validate_price_range(price_min: Any, price_max: Any) -> Tuple[bool, str]:
    """
    Validate that pricing bounds are non-negative and price_min is less than price_max.

    Args:
        price_min: Lower price bound.
        price_max: Upper price bound.

    Returns:
        tuple: (is_valid: bool, message: str)
    """
    if price_min is None or price_max is None:
        return False, "Both price_min and price_max must be provided."

    try:
        p_min = int(price_min)
        p_max = int(price_max)
    except (ValueError, TypeError):
        return False, "Prices must be valid integer numbers."

    if p_min < 0:
        return False, "Minimum price cannot be negative."

    if p_max < 0:
        return False, "Maximum price cannot be negative."

    if p_min >= p_max:
        return False, "Minimum price must be strictly less than maximum price."

    return True, "Price range is valid."


def sanitize_input(text: str, max_length: int = 500) -> str:
    """
    Strip whitespace, neutralize potential script/HTML injection, remove null bytes,
    and truncate string to specified maximum length.

    Args:
        text: Input text string.
        max_length: Maximum allowed character length.

    Returns:
        str: Sanitized clean string.
    """
    if not text:
        return ""

    if not isinstance(text, str):
        text = str(text)

    # Remove null bytes
    sanitized = text.replace("\x00", "")

    # Strip dangerous HTML tags
    sanitized = re.sub(r"<[^>]*>", "", sanitized)

    # Normalize excessive whitespaces
    sanitized = re.sub(r"\s+", " ", sanitized).strip()

    # Truncate to maximum length
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length].strip()

    return sanitized


def validate_business_data(data: dict) -> Tuple[bool, List[str]]:
    """
    Validate business entity attributes before database persistence.
    Required fields: name (non-empty), category (from valid categories), city (non-empty).
    Optional fields validated if present: rating, price_min/price_max, latitude/longitude.

    Args:
        data: Dictionary containing business attributes.

    Returns:
        tuple: (is_valid: bool, errors: list[str])
    """
    errors: List[str] = []

    if not isinstance(data, dict):
        return False, ["Business data must be provided as a dictionary."]

    # Required: name
    name = data.get("name")
    if not name or not isinstance(name, str) or not name.strip():
        errors.append("Business name is required and cannot be empty.")

    # Required: category
    category = data.get("category")
    if not category or not isinstance(category, str) or not category.strip():
        errors.append("Category is required.")
    else:
        valid_cats_lower = {c.lower() for c in CATEGORIES}
        if category.strip().lower() not in valid_cats_lower:
            errors.append(f"Invalid category '{category}'. Must be one of: {', '.join(CATEGORIES[:5])}...")

    # Required: city
    city = data.get("city")
    if not city or not isinstance(city, str) or not city.strip():
        errors.append("City is required.")

    # Optional: rating
    if "rating" in data and data["rating"] is not None:
        if not validate_rating(data["rating"]):
            errors.append("Rating must be a numeric value between 0.0 and 5.0.")

    # Optional: price range
    p_min = data.get("price_min")
    p_max = data.get("price_max")
    if p_min is not None and p_max is not None:
        is_valid_price, price_msg = validate_price_range(p_min, p_max)
        if not is_valid_price:
            errors.append(price_msg)
    elif (p_min is not None and p_max is None) or (p_min is None and p_max is not None):
        errors.append("Both price_min and price_max must be provided together.")

    # Optional: coordinates
    lat = data.get("latitude")
    lon = data.get("longitude")
    if lat is not None and lon is not None:
        if not validate_coordinate(lat, lon):
            errors.append(
                f"Coordinates ({lat}, {lon}) fall outside India's geographic bounds "
                f"[{INDIA_LAT_MIN}-{INDIA_LAT_MAX}°N, {INDIA_LON_MIN}-{INDIA_LON_MAX}°E]."
            )
    elif (lat is not None and lon is None) or (lat is None and lon is not None):
        errors.append("Both latitude and longitude must be provided together.")

    return len(errors) == 0, errors


def validate_csv_file(filepath: str) -> Tuple[bool, str, Optional[pd.DataFrame]]:
    """
    Read a CSV file and verify structure and required columns.
    Required columns for business datasets: 'name', 'category', 'city'.

    Args:
        filepath: File path to CSV on disk.

    Returns:
        tuple: (is_valid: bool, message: str, dataframe_or_None)
    """
    if not filepath or not isinstance(filepath, str):
        return False, "File path must be a non-empty string.", None

    if not os.path.exists(filepath):
        return False, f"File does not exist at path: '{filepath}'.", None

    if not filepath.lower().endswith(".csv"):
        return False, "File extension must be .csv.", None

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        return False, f"Failed to parse CSV file: {str(e)}", None

    if df.empty:
        return False, "The uploaded CSV file contains no data rows.", None

    # Check required columns (case-insensitive check)
    required_cols = {"name", "category", "city"}
    col_mapping = {col.strip().lower(): col for col in df.columns}
    missing_cols = [req for req in required_cols if req not in col_mapping]

    if missing_cols:
        return (
            False,
            f"CSV is missing required column(s): {', '.join(missing_cols)}. "
            f"Found columns: {', '.join(df.columns.tolist())}.",
            None,
        )

    return True, f"CSV is valid with {len(df)} records.", df
