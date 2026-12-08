"""
LocalLens - AI Business Discovery
Configuration Module
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables from .env file if present
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Application metadata
APP_NAME = "LocalLens - AI Business Discovery"
VERSION = "1.0.0"
DEBUG = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")
SECRET_KEY = os.getenv("SECRET_KEY", "locallens-dev-secret-key-change-in-production")

# Database Configuration
DEFAULT_DB_PATH = DATA_DIR / "local_business.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

# Admin credentials
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@locallens.com")

# Session timeout in seconds (1 hour)
SESSION_TIMEOUT = 3600

# Recommendation Engine Weights (Distance, Rating, Review Sentiment + Relevance)
RECOMMENDATION_WEIGHTS = {
    "similarity": 0.25,
    "budget": 0.10,
    "rating": 0.20,
    "sentiment": 0.20,
    "location": 0.20,
    "facilities": 0.05,
}

# Display & Comparison limits
TOP_N_RECOMMENDATIONS = 10
MAX_COMPARE_BUSINESSES = 3

# Business Categories (16 categories relevant to Indian market)
CATEGORIES = [
    "Restaurants",
    "Cafes",
    "Gyms",
    "Hotels",
    "Salons",
    "Hospitals",
    "Pharmacies",
    "Supermarkets",
    "Electronics",
    "Clothing",
    "Bookstores",
    "Bakeries",
    "Opticals",
    "Cinemas",
    "Banks",
    "Petrol Stations",
]

# Major Indian Cities
INDIAN_CITIES = [
    "Bangalore",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Jaipur",
    "Ahmedabad",
    "Lucknow",
    "Surat",
    "Kanpur",
    "Nagpur",
    "Indore",
    "Thane",
    "Bhopal",
    "Visakhapatnam",
    "Vadodara",
    "Coimbatore",
    "Chandigarh",
]

# Budget / Price tiers
PRICE_RANGES = [
    "Budget (< ₹200)",
    "Affordable (₹200-₹500)",
    "Moderate (₹500-₹1000)",
    "Premium (₹1000-₹2000)",
    "Luxury (> ₹2000)",
]

# Standard Amenities & Facilities
FACILITIES = [
    "Wi-Fi",
    "Parking",
    "AC",
    "Outdoor Seating",
    "Home Delivery",
    "Card Payment",
    "Washroom",
    "CCTV",
    "Wheelchair Access",
    "Pet Friendly",
]

# NLTK Data Configuration & Helper
NLTK_DATA_PATH = os.path.join(str(BASE_DIR), "nltk_data")
os.makedirs(NLTK_DATA_PATH, exist_ok=True)


def setup_nltk():
    """
    Configure NLTK data directory and ensure essential resources are available.
    Downloads resources silently if not already present.
    """
    try:
        import nltk

        if NLTK_DATA_PATH not in nltk.data.path:
            nltk.data.path.insert(0, NLTK_DATA_PATH)

        packages = ["punkt", "stopwords", "vader_lexicon"]
        for pkg in packages:
            try:
                nltk.data.find(f"tokenizers/{pkg}" if pkg == "punkt" else f"sentiment/{pkg}" if "vader" in pkg else f"corpora/{pkg}")
            except LookupError:
                nltk.download(pkg, download_dir=NLTK_DATA_PATH, quiet=True)
    except Exception as e:
        # Non-fatal during import, logged or handled by callers
        pass


# Run NLTK setup when config is loaded
setup_nltk()
