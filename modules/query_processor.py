"""
query_processor.py - Natural Language Query Understanding
=========================================================
This module is the 'brain' of our natural language search system.

When a user types: "Find affordable cafes in Bangalore with Wi-Fi and
good reviews under ₹500", this module extracts:
  - category   → "Cafes"
  - city        → "Bangalore"
  - budget      → {"max": 500, "range": "Affordable"}
  - facilities  → ["Wi-Fi"]
  - sentiment   → "positive"
  - keywords    → ["affordable", "peaceful"]

Technique used: Rule-based NLP with keyword matching + regex patterns.
This is interpretable and works without expensive LLMs.
"""

import re
import logging
from typing import Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data class to hold all extracted query components
# ---------------------------------------------------------------------------
@dataclass
class ParsedQuery:
    """
    Structured representation of a user's natural language query.
    All fields are optional - we only populate what we can confidently extract.
    """
    original_query: str = ""
    category: Optional[str] = None
    city: Optional[str] = None
    area: Optional[str] = None
    budget_min: Optional[int] = None
    budget_max: Optional[int] = None
    price_range_label: Optional[str] = None
    facilities: list = field(default_factory=list)
    services: list = field(default_factory=list)
    sentiment_preference: Optional[str] = None  # positive / negative / any
    keywords: list = field(default_factory=list)
    max_distance_km: Optional[float] = None
    confidence_score: float = 0.0  # How confident are we in the extraction?
    warnings: list = field(default_factory=list)  # Feedback for user

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "category": self.category,
            "city": self.city,
            "area": self.area,
            "budget_min": self.budget_min,
            "budget_max": self.budget_max,
            "price_range_label": self.price_range_label,
            "facilities": self.facilities,
            "services": self.services,
            "sentiment_preference": self.sentiment_preference,
            "keywords": self.keywords,
            "max_distance_km": self.max_distance_km,
            "confidence_score": self.confidence_score,
            "warnings": self.warnings,
        }


# ---------------------------------------------------------------------------
# Keyword dictionaries for entity extraction
# ---------------------------------------------------------------------------

CATEGORY_KEYWORDS = {
    "Restaurants": [
        "restaurant", "food", "dining", "dinner", "lunch", "meal", "eat",
        "biryani", "dosa", "thali", "buffet", "cuisine", "eatery", "dhaba"
    ],
    "Cafes": [
        "cafe", "coffee", "cappuccino", "latte", "espresso", "chai", "tea",
        "bakery cafe", "coffee shop", "brew", "cafeteria"
    ],
    "Gyms": [
        "gym", "fitness", "workout", "exercise", "yoga", "crossfit", "strength",
        "bodybuilding", "aerobics", "zumba", "pilates", "health club"
    ],
    "Hotels": [
        "hotel", "stay", "accommodation", "lodge", "inn", "resort", "room",
        "night stay", "hostel", "bed and breakfast", "guesthouse"
    ],
    "Salons": [
        "salon", "haircut", "spa", "beauty", "facial", "massage", "pedicure",
        "manicure", "threading", "waxing", "barbershop", "grooming"
    ],
    "Hospitals": [
        "hospital", "clinic", "doctor", "medical", "healthcare", "physician",
        "specialist", "diagnostic", "emergency", "nursing home", "health centre"
    ],
    "Pharmacies": [
        "pharmacy", "medicine", "drug store", "chemist", "medical store",
        "prescription", "medicines", "tablets", "generic"
    ],
    "Supermarkets": [
        "supermarket", "grocery", "mart", "shopping", "vegetables",
        "fruits", "general store", "hypermarket", "departmental store"
    ],
    "Electronics": [
        "electronics", "mobile", "laptop", "computer", "gadgets", "phone",
        "tv", "refrigerator", "appliance", "repair", "service center"
    ],
    "Bakeries": [
        "bakery", "cake", "bread", "pastry", "biscuit", "muffin", "dessert",
        "sweets", "mithai", "confectionery", "donut", "patisserie"
    ],
    "Opticals": [
        "optical", "opticals", "optician", "spectacle", "spectacles", "specs",
        "glasses", "eyeglasses", "eyewear", "sunglasses", "contact lens",
        "lens", "lenses", "eye test", "eye checkup", "eye check up", "frames",
        "power glasses", "reading glasses"
    ],
    "Clothing": [
        "clothing", "clothes", "fashion", "apparel", "dress", "shirt",
        "saree", "kurta", "boutique", "tailor", "garments", "textile"
    ],
    "Bookstores": [
        "bookstore", "books", "library", "stationery", "notebook", "pen",
        "novel", "textbook", "magazine", "comic"
    ],
    "Cinemas": [
        "cinema", "movie", "film", "theatre", "multiplex", "pvr", "inox",
        "screen", "shows", "tickets"
    ],
    "Banks": [
        "bank", "atm", "finance", "loan", "account", "insurance", "neft",
        "imps", "branch", "savings"
    ],
    "Petrol Stations": [
        "petrol", "fuel", "gas station", "pump", "diesel", "cng", "filling station"
    ],
}

CITY_KEYWORDS = {
    "Bangalore": ["bangalore", "bengaluru", "blr", "namma bengaluru"],
    "Mumbai": ["mumbai", "bombay", "bom", "navi mumbai"],
    "Delhi": ["delhi", "new delhi", "del", "ncr", "gurugram", "noida"],
    "Chennai": ["chennai", "madras", "mas"],
    "Hyderabad": ["hyderabad", "hyd", "secunderabad", "cyberabad"],
    "Pune": ["pune", "puna", "poona"],
    "Kolkata": ["kolkata", "calcutta", "cal"],
    "Jaipur": ["jaipur", "pink city", "jai"],
    "Ahmedabad": ["ahmedabad", "amdavad"],
    "Surat": ["surat"],
    "Lucknow": ["lucknow"],
    "Coimbatore": ["coimbatore", "kovai"],
    "Indore": ["indore"],
    "Nagpur": ["nagpur"],
    "Mysore": ["mysore", "mysuru"],
}

FACILITY_KEYWORDS = {
    "Wi-Fi": ["wifi", "wi-fi", "wi fi", "internet", "wireless"],
    "Parking": ["parking", "car park", "vehicle parking", "bike parking", "valet"],
    "AC": ["ac", "air conditioning", "air conditioned", "cool", "air-conditioned"],
    "Outdoor Seating": ["outdoor", "open air", "terrace", "garden seating", "alfresco"],
    "Home Delivery": ["delivery", "home delivery", "doorstep", "deliver", "swiggy", "zomato"],
    "Card Payment": ["card", "upi", "gpay", "phonepe", "paytm", "digital payment", "online payment"],
    "Washroom": ["washroom", "toilet", "restroom", "bathroom"],
    "CCTV": ["cctv", "security camera", "surveillance"],
    "Wheelchair Access": ["wheelchair", "disabled", "accessible", "disability"],
    "Pet Friendly": ["pet", "dog", "cat", "animal friendly", "pets allowed"],
}

BUDGET_PATTERNS = [
    # "under ₹500", "below ₹1000", "less than 500"
    (r"(?:under|below|less than|within|upto|up to)\s*[₹rs\.]*\s*(\d[\d,]*)", "max"),
    # "above ₹200", "more than 300"
    (r"(?:above|more than|atleast|at least|minimum|min)\s*[₹rs\.]*\s*(\d[\d,]*)", "min"),
    # "budget of ₹500"
    (r"budget\s+(?:of|is|around|about)?\s*[₹rs\.]*\s*(\d[\d,]*)", "max"),
    # "₹200 to ₹500", "Rs 200-500"
    (r"[₹rs\.]*\s*(\d[\d,]*)\s*(?:to|-)\s*[₹rs\.]*\s*(\d[\d,]*)", "range"),
    # "around ₹400"
    (r"(?:around|approximately|nearly|about)\s*[₹rs\.]*\s*(\d[\d,]*)", "approx"),
]

SENTIMENT_PATTERNS = {
    "positive": [
        "good review", "positive review", "highly rated", "best rated",
        "top rated", "excellent review", "great feedback", "loved by people",
        "popular", "recommended", "five star", "5 star"
    ],
    "negative": [
        "bad review", "poor rating", "low rated", "avoid", "worst",
        "terrible feedback"
    ],
}

PRICE_RANGE_LABELS = {
    "budget": ("Budget (< ₹200)", 0, 200),
    "cheap": ("Budget (< ₹200)", 0, 200),
    "inexpensive": ("Budget (< ₹200)", 0, 200),
    "low cost": ("Budget (< ₹200)", 0, 200),
    "affordable": ("Affordable (₹200-₹500)", 200, 500),
    "reasonable": ("Affordable (₹200-₹500)", 200, 500),
    "moderate": ("Moderate (₹500-₹1000)", 500, 1000),
    "mid range": ("Moderate (₹500-₹1000)", 500, 1000),
    "premium": ("Premium (₹1000-₹2000)", 1000, 2000),
    "expensive": ("Premium (₹1000-₹2000)", 1000, 2000),
    "luxury": ("Luxury (> ₹2000)", 2000, 100000),
    "high end": ("Luxury (> ₹2000)", 2000, 100000),
    "fine dining": ("Luxury (> ₹2000)", 2000, 100000),
}


def _contains(text: str, keyword: str) -> bool:
    """
    Whole-word match (allows a plural s/es). Prevents false hits such as
    'cal' inside 'local', 'ac' inside 'place' or 'room' inside 'bathroom'.
    """
    pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?:s|es)?(?![a-z0-9])"
    return re.search(pattern, text) is not None


class QueryProcessor:
    """
    Extracts structured filters from a natural language query.

    Usage:
        processor = QueryProcessor()
        result = processor.process("Affordable cafes in Bangalore with Wi-Fi")
        print(result.category)   # "Cafes"
        print(result.city)       # "Bangalore"
        print(result.budget_max) # 500
    """

    def process(self, query: str) -> ParsedQuery:
        """
        Main entry point. Parse a natural language query into structured fields.

        Args:
            query: User's natural language query string.

        Returns:
            ParsedQuery dataclass with all extracted fields populated.
        """
        if not query or not query.strip():
            pq = ParsedQuery()
            pq.warnings.append("Please enter a search query.")
            return pq

        pq = ParsedQuery(original_query=query)
        query_lower = query.lower()

        # Extract each component
        pq.category = self._extract_category(query_lower)
        pq.city = self._extract_city(query_lower)
        pq.area = self._extract_area(query_lower, pq.city)
        if not pq.city and pq.area:
            pq.city = self._infer_city_from_area(pq.area)
        pq.max_distance_km = self._extract_distance(query_lower)
        self._extract_budget(query_lower, pq)
        pq.facilities = self._extract_facilities(query_lower)
        pq.sentiment_preference = self._extract_sentiment(query_lower)
        pq.keywords = self._extract_general_keywords(query_lower)

        # Calculate confidence: how many fields did we extract?
        filled_fields = sum([
            bool(pq.category), bool(pq.city), bool(pq.budget_max or pq.budget_min),
            bool(pq.facilities), bool(pq.sentiment_preference)
        ])
        pq.confidence_score = round(filled_fields / 5.0, 2)

        # Generate warnings for missing critical info
        if not pq.category:
            pq.warnings.append(
                "Could not detect a business category. Searching across all categories."
            )
        if not pq.city:
            pq.warnings.append(
                "No city detected. Showing results from all locations."
            )

        logger.info(f"Query parsed: category={pq.category}, city={pq.city}, "
                    f"budget_max={pq.budget_max}, facilities={pq.facilities}")
        return pq

    def _extract_category(self, query_lower: str) -> Optional[str]:
        """
        Match category keywords in the query.
        Returns the category with the most keyword matches.
        """
        best_category = None
        best_score = (0, 0)   # (number of matches, longest matched keyword)
        for category, keywords in CATEGORY_KEYWORDS.items():
            matched = [kw for kw in keywords if _contains(query_lower, kw)]
            score = (len(matched), max((len(k) for k in matched), default=0))
            if score > best_score:
                best_score = score
                best_category = category
        return best_category if best_score[0] > 0 else None

    def _extract_city(self, query_lower: str) -> Optional[str]:
        """Match city name from the query."""
        for city, aliases in CITY_KEYWORDS.items():
            if any(_contains(query_lower, alias) for alias in aliases):
                return city
        return None

    def _extract_area(self, query_lower: str, city: Optional[str]) -> Optional[str]:
        """
        Try to extract a neighbourhood/area from the query.
        Matches known Indian city neighborhoods first, then regex patterns.
        """
        try:
            from utils.location_utils import AREA_COORDINATES
            for c_name, areas in AREA_COORDINATES.items():
                if city and c_name.lower() != city.lower():
                    continue
                for area_name in areas.keys():
                    # Check full name or primary token (e.g. "Bandra" in "Bandra West")
                    tokens_to_check = [area_name.lower()]
                    if "/" in area_name:
                        tokens_to_check.extend(p.strip().lower() for p in area_name.split("/"))
                    elif " " in area_name and not area_name.lower().startswith("city center"):
                        first_tok = area_name.split()[0].lower()
                        if len(first_tok) >= 4:
                            tokens_to_check.append(first_tok)
                    if any(_contains(query_lower, tok) for tok in tokens_to_check):
                        return area_name
        except Exception:
            pass

        area_patterns = [
            r"(?:near|in|around|at|from)\s+([a-z\s]+?)\s+(?:area|road|street|nagar|layout|colony|circle|junction)",
            r"(?:near|close to)\s+([a-z][a-z\s]{2,20})",
        ]
        for pattern in area_patterns:
            match = re.search(pattern, query_lower)
            if match:
                area = match.group(1).strip().title()
                if city and area.lower() == city.lower():
                    continue
                if area.lower() in ("me", "my location", "here"):
                    continue
                if len(area) > 2:
                    return area
        return None

    def _infer_city_from_area(self, area: str) -> Optional[str]:
        """Infer city if user mentioned a well-known neighborhood without the city name."""
        try:
            from utils.location_utils import AREA_COORDINATES
            area_l = area.lower()
            for c_name, areas in AREA_COORDINATES.items():
                for a_name in areas.keys():
                    if area_l == a_name.lower() or area_l in a_name.lower():
                        return c_name
        except Exception:
            pass
        return None

    def _extract_distance(self, query_lower: str) -> Optional[float]:
        """Extract max distance in km from phrases like 'within 5 km' or 'under 3km'."""
        match = re.search(r"(?:within|under|below|less than|around|near)\s+(\d+(?:\.\d+)?)\s*(?:km|kms|kilometer|kilometers)\b", query_lower)
        if match:
            try:
                return float(match.group(1))
            except ValueError:
                return None
        return None

    def _extract_budget(self, query_lower: str, pq: ParsedQuery) -> None:
        """
        Extract budget constraints and populate pq.budget_min, pq.budget_max,
        and pq.price_range_label.
        """
        # First try named price range labels
        for label_key, (label_str, pmin, pmax) in PRICE_RANGE_LABELS.items():
            if _contains(query_lower, label_key):
                pq.price_range_label = label_str
                if pq.budget_min is None:
                    pq.budget_min = pmin
                if pq.budget_max is None:
                    pq.budget_max = pmax
                break

        # Then try numeric extraction
        for pattern, kind in BUDGET_PATTERNS:
            match = re.search(pattern, query_lower)
            if match:
                try:
                    if kind == "max":
                        val = int(match.group(1).replace(",", ""))
                        pq.budget_max = val
                    elif kind == "min":
                        val = int(match.group(1).replace(",", ""))
                        pq.budget_min = val
                    elif kind == "range":
                        pq.budget_min = int(match.group(1).replace(",", ""))
                        pq.budget_max = int(match.group(2).replace(",", ""))
                    elif kind == "approx":
                        val = int(match.group(1).replace(",", ""))
                        pq.budget_min = max(0, val - val // 4)
                        pq.budget_max = val + val // 4
                except (ValueError, IndexError):
                    pass
                break

    def _extract_facilities(self, query_lower: str) -> list:
        """Match facility keywords mentioned in the query."""
        found = []
        for facility, keywords in FACILITY_KEYWORDS.items():
            if any(_contains(query_lower, kw) for kw in keywords):
                found.append(facility)
        return found

    def _extract_sentiment(self, query_lower: str) -> Optional[str]:
        """Detect if the user wants businesses with positive/negative reviews."""
        for sentiment, patterns in SENTIMENT_PATTERNS.items():
            if any(p in query_lower for p in patterns):
                return sentiment
        return None

    def _extract_general_keywords(self, query_lower: str) -> list:
        """
        Extract general keywords (non-stopwords) from the query.
        These are used for a broad text search fallback.
        """
        # Remove already extracted entities to get pure keywords
        common_remove = [
            "find", "show", "search", "looking", "want", "need", "best",
            "good", "great", "nice", "near", "around", "with", "and", "or",
            "the", "for", "in", "at", "to", "of", "that", "has", "have",
            "where", "which", "place", "places", "business", "businesses",
        ]
        words = re.findall(r"\b[a-z]{3,}\b", query_lower)
        keywords = [w for w in words if w not in common_remove]
        # Deduplicate while preserving order
        seen = set()
        unique = []
        for kw in keywords:
            if kw not in seen:
                seen.add(kw)
                unique.append(kw)
        return unique[:10]


# Module-level singleton for convenience
_processor_instance = None

def get_query_processor() -> QueryProcessor:
    """Return a shared QueryProcessor instance (singleton pattern)."""
    global _processor_instance
    if _processor_instance is None:
        _processor_instance = QueryProcessor()
    return _processor_instance


def process_query(query: str) -> ParsedQuery:
    """
    Convenience function to process a query without creating a processor object.

    Args:
        query: Natural language search query.

    Returns:
        ParsedQuery with all extracted fields.
    """
    return get_query_processor().process(query)
