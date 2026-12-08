"""
comparison.py - Side-by-Side Business Comparison Module
========================================================
Enables deep comparative analysis between up to 3 establishments.
Generates radar charts, metric comparison tables, rating visualizations,
and customer sentiment breakdowns.
"""

import logging
from typing import List, Dict, Optional, Any
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from utils.helpers import (
    display_rating_stars,
    create_sentiment_donut_chart,
    show_metric_card,
)
from modules.sentiment_analysis import analyze_business_reviews

logger = logging.getLogger(__name__)


class BusinessComparisonResult(list):
    """Hybrid container that behaves both as a list of business dicts and as a dict with 'businesses' and 'comparison_df'."""
    def __init__(self, businesses: List[Dict[str, Any]], comparison_df: pd.DataFrame):
        super().__init__(businesses)
        self.comparison_df = comparison_df
        self.businesses = businesses

    def get(self, key: str, default: Any = None) -> Any:
        if key == "businesses":
            return list(self)
        if key == "comparison_df":
            return self.comparison_df
        return default


def compare_businesses(
    business_ids: List[int],
    session: Any,
    BusinessModel: Any,
    ReviewModel: Any,
    user_lat: Optional[float] = None,
    user_lon: Optional[float] = None,
) -> BusinessComparisonResult:
    """
    Fetch up to 3 businesses by ID from the database, analyze customer reviews
    for each, and compile a structured comparison dictionary and table.

    Args:
        business_ids: List of integer business primary keys (up to 3).
        session: Active SQLAlchemy session.
        BusinessModel: Business ORM model class.
        ReviewModel: Review ORM model class.

    Returns:
        BusinessComparisonResult: Hybrid list and dict of businesses and comparison table.
    """
    if not business_ids or not session:
        return BusinessComparisonResult([], pd.DataFrame())

    target_ids = list(dict.fromkeys(business_ids))[:3]
    business_dicts: List[Dict[str, Any]] = []

    try:
        db_businesses = (
            session.query(BusinessModel)
            .filter(BusinessModel.id.in_(target_ids))
            .all()
        )
        # Preserve input order
        b_map = {b.id: b for b in db_businesses}
        ordered_businesses = [b_map[bid] for bid in target_ids if bid in b_map]

        for b in ordered_businesses:
            b_dict = {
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
                "opening_hours": b.opening_hours or "Not listed",
                "description": b.description or "",
            }

            # Fetch customer reviews and compute sentiment
            db_reviews = (
                session.query(ReviewModel)
                .filter(ReviewModel.business_id == b.id)
                .all()
            )
            review_records = [
                {
                    "review_text": r.review_text,
                    "rating": r.rating,
                    "reviewer_name": r.reviewer_name,
                }
                for r in db_reviews
            ]

            sentiment_res = analyze_business_reviews(review_records)
            b_dict["sentiment_score"] = sentiment_res.get("overall_sentiment_score", 0.0)
            b_dict["positive_percent"] = sentiment_res.get("positive_percent", 0.0)
            b_dict["negative_percent"] = sentiment_res.get("negative_percent", 0.0)
            b_dict["neutral_percent"] = sentiment_res.get("neutral_percent", 0.0)
            b_dict["sentiment_distribution"] = sentiment_res.get(
                "sentiment_distribution", {"Positive": 0, "Neutral": 0, "Negative": 0}
            )
            b_dict["sentiment_summary"] = sentiment_res.get("summary", "")

            if user_lat is not None and user_lon is not None and b.latitude is not None and b.longitude is not None:
                from utils.location_utils import haversine_distance
                b_dict["distance_km"] = haversine_distance(user_lat, user_lon, float(b.latitude), float(b.longitude))
            else:
                b_dict["distance_km"] = None

            business_dicts.append(b_dict)

    except Exception as e:
        logger.error(f"Error querying businesses for comparison: {e}")

    comparison_df = create_comparison_table(business_dicts)
    return BusinessComparisonResult(business_dicts, comparison_df)


def create_radar_chart(businesses: List[Dict[str, Any]]) -> go.Figure:
    """
    Create a Plotly radar/spider chart comparing businesses across 5 dimensions:
    1. Rating (0-5 normalized to 0-100)
    2. Price Value (inverse pricing: lower initial price = higher score)
    3. Sentiment (positive sentiment percentage)
    4. Review Count (normalized based on pool max)
    5. Facility Count (normalized by standard amenity count)

    Args:
        businesses: List of business dictionaries.

    Returns:
        go.Figure: Radar chart figure.
    """
    if not businesses:
        fig = go.Figure()
        fig.update_layout(title="No businesses available for radar comparison")
        return fig

    has_distance = any(b.get("distance_km") is not None for b in businesses)
    categories = ["Rating", "Price Value", "Sentiment", "Review Count", "Facility Count"]
    if has_distance:
        categories.append("Proximity")
    palette = ["#6366F1", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6"]

    # Compute normalization references
    max_reviews = max([b.get("review_count", 0) for b in businesses] + [10])
    max_dist = max([float(b.get("distance_km") or 0.0) for b in businesses] + [1.0])

    fig = go.Figure()

    for i, b in enumerate(businesses):
        # 1. Rating score (0-100)
        rating_val = float(b.get("rating", 0.0) or 0.0)
        rating_score = min(100.0, (rating_val / 5.0) * 100.0)

        # 2. Price Value (inverse: ₹200 gives ~90, ₹3000 gives ~10)
        price_min = b.get("price_min")
        if price_min is not None and price_min > 0:
            price_val_score = max(10.0, min(100.0, 100.0 - (float(price_min) / 30.0)))
        else:
            price_val_score = 50.0

        # 3. Sentiment score (0-100)
        sentiment_score = float(b.get("positive_percent", 50.0) or 50.0)

        # 4. Review count score (0-100)
        review_count = float(b.get("review_count", 0) or 0)
        review_score = min(100.0, (review_count / max_reviews) * 100.0)

        # 5. Facility count score (0-100)
        facilities_str = b.get("facilities", "") or ""
        fac_count = len([f for f in facilities_str.split(",") if f.strip()])
        facility_score = min(100.0, fac_count * 16.0)

        r_values = [rating_score, price_val_score, sentiment_score, review_score, facility_score]
        if has_distance:
            d_val = b.get("distance_km")
            prox_score = max(15.0, 100.0 - (float(d_val) / max(max_dist, 1.0)) * 75.0) if d_val is not None else 50.0
            r_values.append(prox_score)
        # Close the radar loop
        r_closed = r_values + [r_values[0]]
        theta_closed = categories + [categories[0]]

        color = palette[i % len(palette)]
        business_name = b.get("name", f"Business {i+1}")

        fig.add_trace(
            go.Scatterpolar(
                r=r_closed,
                theta=theta_closed,
                fill="toself",
                name=business_name,
                line=dict(color=color, width=2),
                opacity=0.65,
            )
        )

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=9),
                gridcolor="#E5E7EB",
            ),
            angularaxis=dict(
                gridcolor="#E5E7EB",
                linecolor="#D1D5DB",
            ),
        ),
        showlegend=True,
        title=dict(text="Comprehensive Multi-Factor Radar", x=0.5, xanchor="center"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        margin=dict(t=50, b=60, l=40, r=40),
        height=420,
    )

    return fig


def create_comparison_bar_chart(businesses: List[Dict[str, Any]], metric: str = "rating") -> go.Figure:
    """
    Create a styled bar chart comparing businesses on a specific numerical metric.

    Args:
        businesses: List of business dicts.
        metric: Metric identifier ('rating', 'price_min', 'review_count', 'recommendation_score').

    Returns:
        go.Figure: Bar chart figure.
    """
    if not businesses:
        fig = go.Figure()
        fig.update_layout(title="No data available")
        return fig

    names = [b.get("name", f"Business {i+1}") for i, b in enumerate(businesses)]

    metric_configs = {
        "rating": {
            "title": "Star Rating Comparison",
            "y_title": "Rating (out of 5.0)",
            "y_range": [0, 5.2],
            "format": "{:.1f} ⭐",
            "colors": ["#10B981", "#3B82F6", "#F59E0B"],
        },
        "price_min": {
            "title": "Starting Price Comparison",
            "y_title": "Starting Price (₹)",
            "y_range": None,
            "format": "₹{:,}",
            "colors": ["#3B82F6", "#6366F1", "#8B5CF6"],
        },
        "review_count": {
            "title": "Customer Reviews Count",
            "y_title": "Total Reviews",
            "y_range": None,
            "format": "{:,}",
            "colors": ["#F59E0B", "#EC4899", "#14B8A6"],
        },
        "recommendation_score": {
            "title": "Recommendation Match Score",
            "y_title": "Score (%)",
            "y_range": [0, 105],
            "format": "{:.1f}%",
            "colors": ["#6366F1", "#10B981", "#F59E0B"],
        },
        "distance_km": {
            "title": "Distance from Selected Area (Lower is Closer)",
            "y_title": "Distance (km)",
            "y_range": None,
            "format": "{:.2f} km",
            "colors": ["#14B8A6", "#6366F1", "#EC4899"],
        },
    }

    config = metric_configs.get(
        metric,
        {
            "title": f"Comparison by {metric.title()}",
            "y_title": metric.title(),
            "y_range": None,
            "format": "{}",
            "colors": ["#6366F1", "#10B981", "#F59E0B"],
        },
    )

    values = [float(b.get(metric, 0) or 0) for b in businesses]
    text_labels = []
    for v in values:
        try:
            text_labels.append(config["format"].format(int(v) if metric == "price_min" or metric == "review_count" else v))
        except Exception:
            text_labels.append(str(v))

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=values,
                marker=dict(color=config["colors"][: len(names)], line=dict(color="#FFFFFF", width=1.5)),
                text=text_labels,
                textposition="auto",
            )
        ]
    )

    layout_kwargs: Dict[str, Any] = {
        "title": dict(text=config["title"], x=0.5, xanchor="center"),
        "xaxis": dict(title=""),
        "yaxis": dict(title=config["y_title"]),
        "margin": dict(l=30, r=20, t=50, b=40),
        "height": 340,
    }
    if config["y_range"]:
        layout_kwargs["yaxis"]["range"] = config["y_range"]

    fig.update_layout(**layout_kwargs)
    return fig


def create_comparison_table(businesses: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Format business data into a side-by-side comparison table suitable for st.dataframe.

    Columns: Attribute, Business 1, Business 2, Business 3
    Rows: Category, City, Area, Rating, Price Range, Facilities, Services, Sentiment, Reviews Count, Opening Hours

    Args:
        businesses: List of business dicts (up to 3).

    Returns:
        pd.DataFrame: Formatted comparison table.
    """
    if not businesses:
        return pd.DataFrame(columns=["Attribute"])

    columns = ["Attribute"] + [b.get("name", f"Business {i+1}") for i, b in enumerate(businesses)]

    rows_def = [
        ("Category", lambda b: b.get("category", "N/A")),
        ("City", lambda b: b.get("city", "N/A")),
        ("Area", lambda b: b.get("area", "N/A") or "N/A"),
        (
            "Distance (km)",
            lambda b: f"{float(b['distance_km']):.2f} km"
            if b.get("distance_km") is not None
            else "N/A",
        ),
        ("Rating", lambda b: f"{float(b.get('rating', 0.0) or 0.0):.1f} / 5.0"),
        ("Reviews Count", lambda b: f"{int(b.get('review_count', 0) or 0):,}"),
        (
            "Price Range",
            lambda b: b.get("price_range")
            or (f"₹{b.get('price_min')} - ₹{b.get('price_max')}" if b.get("price_min") else "Varies"),
        ),
        (
            "Sentiment",
            lambda b: f"{b.get('positive_percent', 0):.0f}% Positive"
            if b.get("positive_percent") is not None
            else "N/A",
        ),
        (
            "Facilities",
            lambda b: b.get("facilities", "None listed")
            if b.get("facilities")
            else "None listed",
        ),
        (
            "Services",
            lambda b: b.get("services", "Standard") if b.get("services") else "Standard",
        ),
        ("Opening Hours", lambda b: b.get("opening_hours", "Not listed") or "Not listed"),
    ]

    data = []
    for label, extractor in rows_def:
        row = [label]
        for b in businesses:
            row.append(extractor(b))
        data.append(row)

    return pd.DataFrame(data, columns=columns)


def get_winner(businesses: List[Dict[str, Any]], metric: str) -> Dict[str, Any]:
    """
    Identify and return the business that achieves the highest score for a specified metric.

    Args:
        businesses: List of business dictionaries.
        metric: Metric key string ('rating', 'sentiment_score', 'recommendation_score').

    Returns:
        dict: The winning business dictionary.
    """
    if not businesses:
        return {}

    def extract_val(b):
        val = b.get(metric)
        if val is None:
            return -float("inf")
        try:
            return float(val)
        except (ValueError, TypeError):
            return -float("inf")

    winner = max(businesses, key=extract_val)
    return winner


def get_best_overall_pick(businesses: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compare Distance, Rating, and Review Volume/Sentiment to pick the single best business.
    Attaches 'comparison_best_score' (0-100) to each business dict and returns the winner.
    """
    if not businesses:
        return {}

    import math
    max_reviews = max([float(b.get("review_count", 0) or 0) for b in businesses] + [1.0])
    has_dist = any(b.get("distance_km") is not None for b in businesses)

    for b in businesses:
        rating_norm = min(1.0, float(b.get("rating", 0.0) or 0.0) / 5.0)
        rev_count = float(b.get("review_count", 0) or 0)
        rev_norm = math.log1p(rev_count) / math.log1p(max_reviews) if max_reviews > 0 else 0.5
        sent_norm = float(b.get("positive_percent", 50.0) or 50.0) / 100.0
        review_combined = 0.6 * sent_norm + 0.4 * rev_norm

        if has_dist and b.get("distance_km") is not None:
            dist_norm = math.exp(-float(b["distance_km"]) / 8.0)
            total = (0.35 * dist_norm + 0.35 * rating_norm + 0.30 * review_combined) * 100.0
        else:
            total = (0.50 * rating_norm + 0.50 * review_combined) * 100.0

        b["comparison_best_score"] = round(total, 1)

    return max(businesses, key=lambda x: x.get("comparison_best_score", 0.0))


def display_comparison(businesses: List[Dict[str, Any]]):
    """
    Render the comprehensive comparison UI in Streamlit:
    1. Top summary metric cards (Rating, Starting Price, Sentiment) for each business
    2. Interactive Radar chart
    3. Detailed comparison data table
    4. Rating bar chart
    5. Side-by-side customer sentiment donut charts

    Args:
        businesses: List of business dictionaries (up to 3).
    """
    if not businesses:
        st.info("ℹ️ Please select up to 3 businesses to compare.")
        return

    st.subheader(f"🔍 Comparing {len(businesses)} Establishments")

    # 1. Summary metric cards at the top
    st.markdown("#### 🏆 Quick Overview")
    cols = st.columns(len(businesses))
    theme_colors = ["#6366F1", "#10B981", "#F59E0B"]

    for i, (col, b) in enumerate(zip(cols, businesses)):
        with col:
            color = theme_colors[i % len(theme_colors)]
            st.markdown(
                f"<div style='border-top: 4px solid {color}; padding-top: 6px; font-weight: 700; "
                f"font-size: 1.15rem; color: #1F2937; margin-bottom: 8px;'>{b.get('name', 'Business')}</div>",
                unsafe_allow_html=True,
            )

            rating = float(b.get("rating", 0.0) or 0.0)
            show_metric_card(
                title="Customer Rating",
                value=f"{rating:.1f} / 5.0",
                delta=f"{b.get('review_count', 0)} reviews",
                color=color,
            )

            price_min = b.get("price_min")
            price_val = f"₹{price_min:,}" if price_min is not None else b.get("price_range", "Varies")
            show_metric_card(
                title="Starting Price",
                value=price_val,
                delta=b.get("category", ""),
                color=color,
            )

            pos_pct = b.get("positive_percent", 0.0)
            show_metric_card(
                title="Sentiment Approval",
                value=f"{pos_pct:.0f}%",
                delta="Positive reviews",
                color=color,
            )

    st.markdown("---")

    # 2. Radar chart
    st.markdown("#### 🕸️ Multi-Attribute Spider Radar")
    st.caption("Visualizing balanced strengths across Rating, Value, Sentiment, Popularity, and Amenities.")
    radar_fig = create_radar_chart(businesses)
    st.plotly_chart(radar_fig, use_container_width=True)

    # 3. Formatted comparison table
    st.markdown("#### 📋 Attribute Comparison Matrix")
    comp_df = create_comparison_table(businesses)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # 4. Rating Bar Chart
    col_chart1, col_chart2 = st.columns([1, 1])

    with col_chart1:
        st.markdown("#### ⭐ Rating Comparison")
        rating_fig = create_comparison_bar_chart(businesses, "rating")
        st.plotly_chart(rating_fig, use_container_width=True)

    with col_chart2:
        st.markdown("#### 💬 Total Review Volume")
        review_fig = create_comparison_bar_chart(businesses, "review_count")
        st.plotly_chart(review_fig, use_container_width=True)

    # 5. Side-by-side Sentiment Donut Charts
    st.markdown("#### 🎭 Sentiment Breakdown per Business")
    donut_cols = st.columns(len(businesses))
    for col, b in zip(donut_cols, businesses):
        with col:
            st.markdown(f"**{b.get('name', 'Business')}**")
            sent_dist = b.get("sentiment_distribution", {"Positive": 0, "Neutral": 0, "Negative": 0})
            donut_fig = create_sentiment_donut_chart(sent_dist)
            st.plotly_chart(donut_fig, use_container_width=True)
