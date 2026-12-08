"""
explanation_engine.py - Explainable AI Recommendations
========================================================
Every recommendation needs to be EXPLAINABLE — the user should understand
WHY a business was recommended to them.

This module generates human-readable explanations for each recommendation
based on the actual calculated scores, not fabricated text.

For each recommended business we generate:
1. A main explanation sentence
2. Positive aspects (what makes it a good match)
3. Potential concerns (what might not be ideal)
4. A match breakdown showing each scoring component
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def generate_explanation(
    business: Dict,
    parsed_query,
    score_breakdown: Optional[Dict] = None,
) -> Dict:
    """
    Generate a full explanation for why a business was recommended.

    Args:
        business: Business dict with all attributes + score fields.
        parsed_query: ParsedQuery object with user's preferences.
        score_breakdown: Dict of individual score components (optional).

    Returns:
        Dict with explanation, positives, concerns, match_breakdown.
    """
    positives = []
    concerns = []
    main_explanation_parts = []

    rec_score = business.get("recommendation_score", 0)

    # -----------------------------------------------------------------------
    # Category Match
    # -----------------------------------------------------------------------
    if parsed_query.category and business.get("category"):
        if business["category"].lower() == parsed_query.category.lower():
            main_explanation_parts.append(
                f"it matches your preferred category ({business['category']})"
            )
            positives.append(f"✅ Category: {business['category']} matches your request")
        else:
            concerns.append(
                f"⚠️ Category: {business['category']} (you searched for {parsed_query.category})"
            )

    # -----------------------------------------------------------------------
    # Location & Distance Match
    # -----------------------------------------------------------------------
    city = business.get("city", "")
    area = business.get("area", "")
    distance_km = business.get("distance_km")

    if distance_km is not None:
        dist_val = float(distance_km)
        if dist_val <= 2.5:
            positives.append(f"📏 Very close: only {dist_val:.2f} km from your reference location")
            main_explanation_parts.append(f"is just {dist_val:.1f} km away")
        elif dist_val <= 6.0:
            positives.append(f"📏 Convenient distance: {dist_val:.2f} km from your reference location")
            main_explanation_parts.append(f"is nearby ({dist_val:.1f} km)")
        else:
            concerns.append(f"📏 Farther away: {dist_val:.2f} km from your reference location")

    if parsed_query.city and city:
        if city.lower() == parsed_query.city.lower():
            positives.append(f"📍 Located in {city}")
            if distance_km is None:
                main_explanation_parts.append(f"located in {city}")
        else:
            concerns.append(f"⚠️ Located in {city} (you searched for {parsed_query.city})")

    if parsed_query.area and area:
        if parsed_query.area.lower() in area.lower():
            positives.append(f"📍 Located in {area} area")

    # -----------------------------------------------------------------------
    # Budget Match
    # -----------------------------------------------------------------------
    price_min = business.get("price_min", 0) or 0
    price_max = business.get("price_max", 10000) or 10000
    price_range = business.get("price_range", "")
    budget_score = business.get("budget_score", 50)

    if parsed_query.budget_max:
        if price_min <= parsed_query.budget_max:
            positives.append(
                f"💰 Budget friendly: starts from ₹{price_min} (your max: ₹{parsed_query.budget_max})"
            )
            main_explanation_parts.append("fits within your budget")
        else:
            concerns.append(
                f"💸 May exceed budget: starts from ₹{price_min} (your max: ₹{parsed_query.budget_max})"
            )
    elif price_range:
        positives.append(f"💰 Price range: {price_range}")

    # -----------------------------------------------------------------------
    # Rating
    # -----------------------------------------------------------------------
    rating = business.get("rating", 0.0) or 0.0
    review_count = business.get("review_count", 0) or 0

    if rating >= 4.5:
        positives.append(f"⭐ Excellent rating: {rating}/5.0 ({review_count} reviews)")
        main_explanation_parts.append("has an excellent customer rating")
    elif rating >= 4.0:
        positives.append(f"⭐ High rating: {rating}/5.0 ({review_count} reviews)")
        main_explanation_parts.append("has a high customer rating")
    elif rating >= 3.5:
        positives.append(f"⭐ Good rating: {rating}/5.0 ({review_count} reviews)")
    elif rating > 0:
        concerns.append(f"⚠️ Moderate rating: {rating}/5.0 ({review_count} reviews)")

    # -----------------------------------------------------------------------
    # Sentiment
    # -----------------------------------------------------------------------
    sentiment_score = business.get("sentiment_score", 50)
    if sentiment_score >= 70:
        positives.append(f"😊 Very positive customer reviews ({sentiment_score:.0f}% positive)")
        main_explanation_parts.append("has very positive customer feedback")
    elif sentiment_score >= 50:
        positives.append(f"😊 Mostly positive reviews ({sentiment_score:.0f}% positive)")
    elif sentiment_score > 0:
        concerns.append(f"⚠️ Mixed customer reviews ({sentiment_score:.0f}% positive)")

    # -----------------------------------------------------------------------
    # Facilities Match
    # -----------------------------------------------------------------------
    if parsed_query.facilities:
        available_facilities = [
            f.strip() for f in str(business.get("facilities", "")).split(",") if f.strip()
        ]
        available_lower = [f.lower() for f in available_facilities]
        matched_facilities = []
        missing_facilities = []

        for facility in parsed_query.facilities:
            if facility.lower() in available_lower:
                matched_facilities.append(facility)
            else:
                missing_facilities.append(facility)

        if matched_facilities:
            positives.append(
                f"🏪 Offers requested facilities: {', '.join(matched_facilities)}"
            )
            if len(matched_facilities) == len(parsed_query.facilities):
                main_explanation_parts.append("provides all requested facilities")
            else:
                main_explanation_parts.append(
                    f"provides {len(matched_facilities)} of your requested facilities"
                )

        if missing_facilities:
            concerns.append(
                f"❌ Missing facilities: {', '.join(missing_facilities)}"
            )
    elif business.get("facilities"):
        facilities_list = [
            f.strip() for f in str(business["facilities"]).split(",") if f.strip()
        ][:5]
        if facilities_list:
            positives.append(f"🏪 Available facilities: {', '.join(facilities_list)}")

    # -----------------------------------------------------------------------
    # Additional Business Info
    # -----------------------------------------------------------------------
    if business.get("opening_hours"):
        positives.append(f"🕐 Hours: {business['opening_hours']}")

    if business.get("services"):
        services_list = [s.strip() for s in str(business["services"]).split(",")][:3]
        if services_list:
            positives.append(f"🛎️ Services: {', '.join(services_list)}")

    # -----------------------------------------------------------------------
    # Build main explanation sentence
    # -----------------------------------------------------------------------
    if main_explanation_parts:
        main_explanation = (
            f"**{business.get('name', 'This business')}** is recommended because "
            + " and ".join(main_explanation_parts[:3])
            + "."
        )
    else:
        main_explanation = (
            f"**{business.get('name', 'This business')}** is a good match for your query "
            f"with a recommendation score of {rec_score:.1f}%."
        )

    # -----------------------------------------------------------------------
    # Match breakdown (score breakdown per factor)
    # -----------------------------------------------------------------------
    match_breakdown = {
        "Overall Match": f"{rec_score:.1f}%",
        "Distance": f"{business.get('distance_km'):.1f} km" if business.get("distance_km") is not None else "N/A",
        "Proximity Score": f"{business.get('location_score', 0):.1f}%",
        "Rating Quality": f"{business.get('rating_score', 0):.1f}%",
        "Review Sentiment": f"{business.get('sentiment_score', 0):.1f}%",
        "Query Similarity": f"{business.get('similarity_score', 0):.1f}%",
        "Budget Fit": f"{business.get('budget_score', 0):.1f}%",
    }

    return {
        "main_explanation": main_explanation,
        "positives": positives,
        "concerns": concerns,
        "match_breakdown": match_breakdown,
        "recommendation_score": rec_score,
    }


def generate_batch_explanations(
    recommendations: List[Dict],
    parsed_query,
) -> List[Dict]:
    """
    Generate explanations for a list of recommended businesses.

    Args:
        recommendations: List of business dicts from the recommendation engine.
        parsed_query: ParsedQuery object.

    Returns:
        Same list with an 'explanation' key added to each business dict.
    """
    enriched = []
    for business in recommendations:
        explanation = generate_explanation(business, parsed_query)
        business_copy = business.copy()
        business_copy["explanation"] = explanation
        enriched.append(business_copy)
    return enriched


def get_recommendation_quality_label(score: float) -> tuple:
    """
    Convert a recommendation score (0-100) into a human-readable label and color.

    Returns:
        Tuple of (label_string, color_hex).
    """
    if score >= 80:
        return ("Excellent Match", "#2ecc71")
    elif score >= 65:
        return ("Good Match", "#27ae60")
    elif score >= 50:
        return ("Fair Match", "#f39c12")
    elif score >= 35:
        return ("Partial Match", "#e67e22")
    else:
        return ("Low Match", "#e74c3c")
