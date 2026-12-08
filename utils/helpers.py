"""
helpers.py - Streamlit UI and Visualization Helpers
====================================================
Rich UI components, interactive Plotly visualizations, styled metrics,
badge formatters, and pagination helpers for LocalLens.
"""

import math
import html
from typing import List, Dict, Optional, Any
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def display_rating_stars(rating: Optional[float]) -> str:
    """
    Convert a numeric rating to a star visualization string.
    Example: 4.3 -> '⭐⭐⭐⭐☆ (4.3)'

    Args:
        rating: Floating point rating between 0.0 and 5.0.

    Returns:
        str: Star string with numerical representation.
    """
    if rating is None:
        return "☆☆☆☆☆ (0.0)"

    try:
        r = float(rating)
    except (ValueError, TypeError):
        return "☆☆☆☆☆ (0.0)"

    r = max(0.0, min(5.0, r))
    star_count = max(0, min(5, int(round(r + 1e-9))))
    empty_count = 5 - star_count

    return f"{'⭐' * star_count}{'☆' * empty_count} ({r:.1f})"


def format_facilities_badges(facilities_str: Optional[str]) -> str:
    """
    Convert a comma-separated facilities string into HTML styled pill badges.
    Example: 'Wi-Fi, Parking, AC' -> HTML badge elements

    Args:
        facilities_str: Comma-separated string of amenities.

    Returns:
        str: Safe HTML string containing styled badge spans.
    """
    if not facilities_str or not isinstance(facilities_str, str):
        return ""

    facilities = [f.strip() for f in facilities_str.split(",") if f.strip()]
    if not facilities:
        return ""

    badge_html_parts = []
    for facility in facilities:
        escaped_facility = html.escape(facility)
        badge = (
            f'<span style="background-color: #EEF2FF; color: #4338CA; '
            f'border: 1px solid #C7D2FE; padding: 3px 10px; border-radius: 12px; '
            f'font-size: 0.78rem; font-weight: 500; margin-right: 6px; '
            f'margin-bottom: 5px; display: inline-block;">'
            f'{escaped_facility}</span>'
        )
        badge_html_parts.append(badge)

    return "".join(badge_html_parts)


def show_metric_card(
    title: str,
    value: str,
    delta: Optional[str] = None,
    color: str = "#6C63FF",
):
    """
    Display a stylized metric card using Streamlit markdown with HTML.

    Args:
        title: Title/label of the metric.
        value: Main numeric/text value.
        delta: Optional change or subtitle text.
        color: Accent border color hex code.
    """
    escaped_title = html.escape(str(title))
    escaped_value = html.escape(str(value))

    delta_html = ""
    if delta is not None:
        escaped_delta = html.escape(str(delta))
        delta_color = "#10B981" if not str(delta).startswith("-") else "#EF4444"
        delta_html = (
            f'<div style="font-size: 0.82rem; color: {delta_color}; '
            f'font-weight: 600; margin-top: 4px;">{escaped_delta}</div>'
        )

    card_html = f"""
    <div style="background-color: #FFFFFF; border-left: 5px solid {color};
                border-radius: 8px; padding: 14px 18px; margin-bottom: 12px;
                box-shadow: 0 1px 3px rgba(0,0,0,0.08); border-top: 1px solid #F3F4F6;
                border-right: 1px solid #F3F4F6; border-bottom: 1px solid #F3F4F6;">
        <div style="font-size: 0.82rem; color: #6B7280; text-transform: uppercase;
                    letter-spacing: 0.05em; font-weight: 600;">{escaped_title}</div>
        <div style="font-size: 1.6rem; font-weight: 700; color: #111827;
                    margin-top: 4px; line-height: 1.2;">{escaped_value}</div>
        {delta_html}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def display_business_card(
    business: dict,
    show_score: bool = True,
    show_explanation: bool = False,
):
    """
    Render a styled Streamlit business card within an st.container.

    Args:
        business: Dictionary of business attributes and optional scores/explanations.
        show_score: Whether to display the recommendation match score.
        show_explanation: Whether to render expandable explanation section.
    """
    name = business.get("name", "Unnamed Business")
    category = business.get("category", "General")
    city = business.get("city", "")
    area = business.get("area", "")
    rating = business.get("rating", 0.0)
    review_count = business.get("review_count", 0)
    price_range = business.get("price_range", "")
    price_min = business.get("price_min")
    price_max = business.get("price_max")
    facilities = business.get("facilities", "")
    opening_hours = business.get("opening_hours", "")
    address = business.get("address", "")
    rec_score = business.get("recommendation_score")

    location_parts = [p for p in [area, city] if p]
    location_str = ", ".join(location_parts) if location_parts else "Location not specified"

    # Price string formatting
    if price_range:
        price_display = price_range
    elif price_min is not None and price_max is not None:
        price_display = f"₹{price_min:,} - ₹{price_max:,}"
    elif price_min is not None:
        price_display = f"From ₹{price_min:,}"
    else:
        price_display = "Pricing varies"

    with st.container():
        # Header banner with Name and Category badge
        card_header = f"""
        <div style="display: flex; justify-content: space-between; align-items: baseline;
                    margin-bottom: 6px; flex-wrap: wrap; gap: 8px;">
            <h3 style="margin: 0; font-size: 1.25rem; font-weight: 700; color: #1F2937;">{html.escape(name)}</h3>
            <span style="background-color: #F3F4F6; color: #374151; padding: 2px 10px;
                        border-radius: 9999px; font-size: 0.78rem; font-weight: 600;
                        border: 1px solid #E5E7EB;">{html.escape(category)}</span>
        </div>
        """
        st.markdown(card_header, unsafe_allow_html=True)

        col1, col2 = st.columns([3, 2])

        with col1:
            st.markdown(f"📍 **{html.escape(location_str)}**")
            stars_text = display_rating_stars(rating)
            st.markdown(f"{stars_text} &nbsp;·&nbsp; *({review_count} reviews)*")
            st.markdown(f"💰 **Price:** {html.escape(price_display)}")
            if opening_hours:
                st.markdown(f"🕒 **Hours:** {html.escape(opening_hours)}")
            if address:
                st.caption(f"🏠 {html.escape(address)}")

        with col2:
            if show_score and rec_score is not None:
                score_val = float(rec_score)
                if score_val >= 80:
                    bar_color = "#10B981"  # Emerald green
                    badge_label = "Excellent Match"
                elif score_val >= 60:
                    bar_color = "#3B82F6"  # Blue
                    badge_label = "Good Match"
                elif score_val >= 40:
                    bar_color = "#F59E0B"  # Amber
                    badge_label = "Fair Match"
                else:
                    bar_color = "#EF4444"  # Red
                    badge_label = "Low Match"

                score_html = f"""
                <div style="background-color: #F9FAFB; border: 1px solid #E5E7EB;
                            border-radius: 8px; padding: 10px 14px; text-align: center;">
                    <div style="font-size: 0.75rem; text-transform: uppercase; color: #6B7280; font-weight: 600;">
                        Recommendation Match
                    </div>
                    <div style="font-size: 1.5rem; font-weight: 800; color: {bar_color}; margin: 2px 0;">
                        {score_val:.1f}%
                    </div>
                    <div style="background-color: #E5E7EB; border-radius: 9999px; height: 6px; width: 100%; overflow: hidden;">
                        <div style="background-color: {bar_color}; width: {min(100.0, score_val)}%; height: 100%;"></div>
                    </div>
                    <div style="font-size: 0.72rem; color: #4B5563; font-weight: 500; margin-top: 4px;">
                        {badge_label}
                    </div>
                </div>
                """
                st.markdown(score_html, unsafe_allow_html=True)

        # Facilities badges
        if facilities:
            badges_html = format_facilities_badges(facilities)
            st.markdown(f"<div style='margin-top: 8px;'>{badges_html}</div>", unsafe_allow_html=True)

        # Explanation Expander
        if show_explanation and business.get("explanation"):
            exp = business["explanation"]
            with st.expander("💡 Why this recommendation?", expanded=False):
                if exp.get("main_explanation"):
                    st.markdown(exp["main_explanation"])

                pos_col, con_col = st.columns(2)
                with pos_col:
                    st.markdown("##### ✅ Highlights")
                    positives = exp.get("positives", [])
                    if positives:
                        for p in positives:
                            st.markdown(f"- {p}")
                    else:
                        st.caption("No specific highlights noted.")

                with con_col:
                    st.markdown("##### ⚠️ Considerations")
                    concerns = exp.get("concerns", [])
                    if concerns:
                        for c in concerns:
                            st.markdown(f"- {c}")
                    else:
                        st.caption("No major concerns identified.")

                # Match Breakdown Table if available
                breakdown = exp.get("match_breakdown")
                if breakdown and isinstance(breakdown, dict):
                    st.markdown("---")
                    st.markdown("##### 📊 Match Score Breakdown")
                    bd_cols = st.columns(len(breakdown))
                    for col, (metric_name, metric_val) in zip(bd_cols, breakdown.items()):
                        with col:
                            st.caption(metric_name)
                            st.markdown(f"**{metric_val}**")

        st.markdown("<hr style='margin: 14px 0 16px 0; border: none; border-top: 1px solid #E5E7EB;'>", unsafe_allow_html=True)


def create_sentiment_donut_chart(sentiment_data: dict) -> go.Figure:
    """
    Create a Plotly donut chart representing customer sentiment distribution.

    Args:
        sentiment_data: Dictionary containing sentiment counts (keys: Positive, Negative, Neutral).

    Returns:
        go.Figure: Donut chart figure.
    """
    pos_count = sentiment_data.get("Positive", sentiment_data.get("positive", 0))
    neu_count = sentiment_data.get("Neutral", sentiment_data.get("neutral", 0))
    neg_count = sentiment_data.get("Negative", sentiment_data.get("negative", 0))

    labels = ["Positive", "Neutral", "Negative"]
    values = [pos_count, neu_count, neg_count]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    total = sum(values)
    if total == 0:
        values = [1]
        labels = ["No Reviews"]
        colors = ["#CBD5E1"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.6,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent" if total > 0 else "label",
                hoverinfo="label+value+percent",
                direction="clockwise",
            )
        ]
    )

    fig.update_layout(
        title=dict(text="Customer Sentiment Distribution", x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(t=40, b=30, l=15, r=15),
        height=320,
    )
    return fig


def create_rating_bar_chart(businesses: list) -> go.Figure:
    """
    Create a horizontal bar chart comparing business names vs ratings.
    Bars are dynamically color-coded:
    - Green (>= 4.0)
    - Orange (3.0 - 3.9)
    - Red (< 3.0)

    Args:
        businesses: List of business dictionaries.

    Returns:
        go.Figure: Horizontal bar chart figure.
    """
    if not businesses:
        fig = go.Figure()
        fig.update_layout(title="No businesses available to compare ratings")
        return fig

    # Take up to 15 businesses for clear visualization
    subset = list(reversed(businesses[:15]))
    names = [b.get("name", "Unknown") for b in subset]
    ratings = [float(b.get("rating", 0.0) or 0.0) for b in subset]

    colors = []
    for r in ratings:
        if r >= 4.0:
            colors.append("#2ecc71")
        elif r >= 3.0:
            colors.append("#f39c12")
        else:
            colors.append("#e74c3c")

    fig = go.Figure(
        data=[
            go.Bar(
                y=names,
                x=ratings,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=1)),
                text=[f"{r:.1f} ⭐" for r in ratings],
                textposition="auto",
            )
        ]
    )

    fig.update_layout(
        title=dict(text="Business Star Ratings", x=0.5, xanchor="center"),
        xaxis=dict(title="Rating (out of 5.0)", range=[0, 5.2], dtick=1.0),
        yaxis=dict(title=""),
        margin=dict(l=10, r=20, t=40, b=40),
        height=max(300, len(names) * 35),
    )
    return fig


def create_price_distribution_chart(businesses: list) -> go.Figure:
    """
    Create a pie chart showing the distribution of price ranges among businesses.

    Args:
        businesses: List of business dicts with 'price_range' key.

    Returns:
        go.Figure: Pie chart figure.
    """
    if not businesses:
        fig = go.Figure()
        fig.update_layout(title="No price range data available")
        return fig

    price_ranges = [b.get("price_range") or "Unspecified" for b in businesses]
    series = pd.Series(price_ranges).value_counts()

    palette = ["#6366F1", "#3B82F6", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=series.index.tolist(),
                values=series.values.tolist(),
                hole=0.4,
                marker=dict(colors=palette[: len(series)], line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                hoverinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        title=dict(text="Price Range Breakdown", x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(t=40, b=40, l=15, r=15),
        height=320,
    )
    return fig


def create_category_chart(category_counts: dict) -> go.Figure:
    """
    Create a vibrant Plotly bar chart of business categories sorted descending.

    Args:
        category_counts: Dict of category names and their integer counts.

    Returns:
        go.Figure: Bar chart figure.
    """
    if not category_counts:
        fig = go.Figure()
        fig.update_layout(title="No category data available")
        return fig

    sorted_cats = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
    cats = [c[0] for c in sorted_cats]
    counts = [c[1] for c in sorted_cats]

    fig = go.Figure(
        data=[
            go.Bar(
                x=cats,
                y=counts,
                marker=dict(
                    color=counts,
                    colorscale="Viridis",
                    line=dict(color="#FFFFFF", width=1),
                ),
                text=counts,
                textposition="auto",
            )
        ]
    )

    fig.update_layout(
        title=dict(text="Establishments by Category", x=0.5, xanchor="center"),
        xaxis=dict(title="Category", tickangle=-40),
        yaxis=dict(title="Number of Businesses"),
        margin=dict(l=20, r=20, t=40, b=80),
        height=380,
    )
    return fig


def create_score_comparison_chart(
    businesses: list, field: str = "recommendation_score"
) -> go.Figure:
    """
    Grouped bar chart comparing multiple recommendation score components across businesses.

    Args:
        businesses: List of business dicts with score fields.
        field: Default field or primary focus metric.

    Returns:
        go.Figure: Grouped bar chart comparing score metrics.
    """
    if not businesses:
        fig = go.Figure()
        fig.update_layout(title="No score data available for comparison")
        return fig

    # Compare up to 5 businesses
    subset = businesses[:5]
    names = [b.get("name", f"Business {i+1}") for i, b in enumerate(subset)]

    score_metrics = [
        ("Query Similarity", "similarity_score", "#3B82F6"),
        ("Budget Fit", "budget_score", "#10B981"),
        ("Rating Quality", "rating_score", "#F59E0B"),
        ("Sentiment", "sentiment_score", "#8B5CF6"),
        ("Location Match", "location_score", "#EC4899"),
        ("Facilities Match", "facility_score", "#14B8A6"),
        ("Overall Score", "recommendation_score", "#6366F1"),
    ]

    fig = go.Figure()
    for metric_label, key, color in score_metrics:
        values = [float(b.get(key, 0.0) or 0.0) for b in subset]
        fig.add_trace(
            go.Bar(
                name=metric_label,
                x=names,
                y=values,
                marker_color=color,
            )
        )

    fig.update_layout(
        barmode="group",
        title=dict(text="Multi-Factor Score Comparison", x=0.5, xanchor="center"),
        xaxis=dict(title=""),
        yaxis=dict(title="Score (%)", range=[0, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=40, b=90),
        height=400,
    )
    return fig


def paginate_list(items: list, page_size: int = 10, page_key: str = "page") -> list:
    """
    Implement pagination for list elements using Streamlit session state and controls.

    Args:
        items: Full list of items to paginate.
        page_size: Number of items per page.
        page_key: Unique session state key for tracking current page.

    Returns:
        list: Sub-list of items for the currently active page.
    """
    if not items:
        return []

    total_items = len(items)
    total_pages = max(1, math.ceil(total_items / page_size))

    if page_key not in st.session_state:
        st.session_state[page_key] = 1

    # Clamp page index within valid range
    if st.session_state[page_key] > total_pages:
        st.session_state[page_key] = total_pages
    if st.session_state[page_key] < 1:
        st.session_state[page_key] = 1

    current_page = st.session_state[page_key]

    start_idx = (current_page - 1) * page_size
    end_idx = min(start_idx + page_size, total_items)
    page_items = items[start_idx:end_idx]

    # Only show pagination buttons if more than one page exists
    if total_pages > 1:
        col_prev, col_info, col_next = st.columns([1, 2, 1])

        with col_prev:
            if st.button("⬅️ Previous", key=f"{page_key}_btn_prev", disabled=(current_page <= 1)):
                st.session_state[page_key] -= 1
                st.rerun()

        with col_info:
            st.markdown(
                f"<div style='text-align: center; line-height: 2.2; font-weight: 500; font-size: 0.9rem;'>"
                f"Page <strong>{current_page}</strong> of <strong>{total_pages}</strong> "
                f"({total_items} items)</div>",
                unsafe_allow_html=True,
            )

        with col_next:
            if st.button("Next ➡️", key=f"{page_key}_btn_next", disabled=(current_page >= total_pages)):
                st.session_state[page_key] += 1
                st.rerun()

    return page_items


def show_empty_state(message: str, icon: str = "🔍"):
    """
    Display a stylized empty state notification with icon and message.

    Args:
        message: Descriptive explanation message.
        icon: Emoji or icon character.
    """
    html_content = f"""
    <div style="text-align: center; padding: 40px 20px; background-color: #F9FAFB;
                border: 2px dashed #E5E7EB; border-radius: 12px; margin: 20px 0;">
        <div style="font-size: 3rem; margin-bottom: 12px;">{icon}</div>
        <div style="font-size: 1.1rem; font-weight: 600; color: #374151; margin-bottom: 6px;">
            {html.escape(message)}
        </div>
        <div style="font-size: 0.88rem; color: #6B7280;">
            Try broadening your search criteria or selecting a different location.
        </div>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)


def show_success(message: str):
    """
    Display custom-styled success alert.
    """
    st.markdown(
        f"""
        <div style="background-color: #ECFDF5; border-left: 4px solid #10B981;
                    padding: 12px 16px; border-radius: 6px; margin: 10px 0;
                    color: #065F46; font-weight: 500;">
            ✅ {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_error(message: str):
    """
    Display custom-styled error alert.
    """
    st.markdown(
        f"""
        <div style="background-color: #FEF2F2; border-left: 4px solid #EF4444;
                    padding: 12px 16px; border-radius: 6px; margin: 10px 0;
                    color: #991B1B; font-weight: 500;">
            ❌ {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_info(message: str):
    """
    Display custom-styled info alert.
    """
    st.markdown(
        f"""
        <div style="background-color: #EFF6FF; border-left: 4px solid #3B82F6;
                    padding: 12px 16px; border-radius: 6px; margin: 10px 0;
                    color: #1E40AF; font-weight: 500;">
            ℹ️ {html.escape(message)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_login_gate(
    title: str = "Sign In to LocalLens",
    subtitle: str = "Log in or create an account to search, compare distance, ratings & reviews, and get the best local recommendations.",
    key_prefix: str = "gate",
) -> None:
    """
    Render an attractive split-layout Login & Registration screen and stop page execution
    when the user is not yet authenticated.
    """
    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.markdown(
            f"""
            <div class='auth-brand-panel'>
                <div class='auth-brand-badge'>✨ Google-Maps-Style Accuracy</div>
                <div class='hero-title' style='text-align:left; font-size:2.5rem; margin-bottom:0.5rem;'>
                    🔍 LocalLens AI
                </div>
                <p style='color:#C7CEDB; font-size:1.02rem; line-height:1.55; margin-bottom:1.2rem;'>
                    {html.escape(subtitle)}
                </p>
                <div class='auth-feature-item'>
                    <div style='font-size:1.5rem;'>📏</div>
                    <div>
                        <div style='font-weight:700; color:#E8EAED;'>Real Distance Comparison</div>
                        <div style='font-size:0.84rem; color:#9AA3B2;'>Haversine distance in km from your exact city &amp; neighborhood.</div>
                    </div>
                </div>
                <div class='auth-feature-item'>
                    <div style='font-size:1.5rem;'>⭐</div>
                    <div>
                        <div style='font-weight:700; color:#E8EAED;'>Ratings &amp; Review Intelligence</div>
                        <div style='font-size:0.84rem; color:#9AA3B2;'>Compares star ratings, review volume, and VADER customer sentiment.</div>
                    </div>
                </div>
                <div class='auth-feature-item'>
                    <div style='font-size:1.5rem;'>🏆</div>
                    <div>
                        <div style='font-weight:700; color:#E8EAED;'>Best Pick Guaranteed</div>
                        <div style='font-size:0.84rem; color:#9AA3B2;'>Automatically surfaces the #1 best place tailored to what you need.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(
            f"""
            <div class='auth-card-header'>
                <div style='font-size:1.5rem; font-weight:800; color:#E8EAED;'>🔐 {html.escape(title)}</div>
                <div style='font-size:0.86rem; color:#9AA3B2; margin-top:0.25rem;'>
                    Enter your credentials to unlock AI search &amp; comparison
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_login, tab_reg = st.tabs(["🔑 Sign In", "🚀 Create Account"])

        with tab_login:
            with st.form(f"{key_prefix}_login_form"):
                username = st.text_input("Username", placeholder="Enter your username", key=f"{key_prefix}_u")
                password = st.text_input("Password", type="password", placeholder="Enter your password", key=f"{key_prefix}_p")
                submitted = st.form_submit_button("🔓 Sign In & Start Searching", use_container_width=True, type="primary")

            if submitted:
                if username and password:
                    try:
                        from modules.authentication import login_user
                        res = login_user(username, password)
                        if res.get("success"):
                            st.session_state["logged_in"] = True
                            st.session_state["user"] = res["user"]
                            st.session_state["role"] = res["user"].get("role", "user")
                            st.success(f"✅ Welcome, {res['user']['username']}!")
                            st.rerun()
                        else:
                            st.error(f"❌ {res.get('message', 'Invalid credentials')}")
                    except Exception as e:
                        st.error(f"Login error: {e}")
                else:
                    st.warning("Please enter both username and password.")

            st.markdown(
                """
                <div style='background:rgba(108,99,255,0.1); border:1px solid rgba(108,99,255,0.28);
                            border-radius:12px; padding:0.75rem 1rem; margin-top:0.75rem; font-size:0.83rem; color:#B4B8FF;'>
                    <b>Demo Login:</b> Username <code>admin</code> &nbsp;|&nbsp; Password <code>admin123</code>
                    <br><span style='color:#9AA3B2;'>Or create your own personal account in the next tab.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with tab_reg:
            with st.form(f"{key_prefix}_register_form"):
                reg_user = st.text_input("Choose Username", placeholder="3-20 characters", key=f"{key_prefix}_ru")
                reg_email = st.text_input("Email Address", placeholder="you@example.com", key=f"{key_prefix}_re")
                reg_pass = st.text_input("Password", type="password", placeholder="Minimum 6 characters", key=f"{key_prefix}_rp")
                reg_conf = st.text_input("Confirm Password", type="password", placeholder="Repeat password", key=f"{key_prefix}_rc")
                reg_sub = st.form_submit_button("✨ Register & Unlock Search", use_container_width=True, type="primary")

            if reg_sub:
                if not all([reg_user, reg_email, reg_pass, reg_conf]):
                    st.error("Please fill in all registration fields.")
                elif reg_pass != reg_conf:
                    st.error("Passwords do not match.")
                else:
                    try:
                        from modules.authentication import register_user, login_user
                        res = register_user(reg_user, reg_email, reg_pass)
                        if res.get("success"):
                            login_res = login_user(reg_user, reg_pass)
                            if login_res.get("success"):
                                st.session_state["logged_in"] = True
                                st.session_state["user"] = login_res["user"]
                                st.session_state["role"] = login_res["user"].get("role", "user")
                                st.success("✅ Account created! Logging you in...")
                                st.rerun()
                            else:
                                st.success("✅ Account created! Please sign in on the Sign In tab.")
                        else:
                            st.error(f"❌ {res.get('message', 'Registration failed.')}")
                    except Exception as e:
                        st.error(f"Registration error: {e}")


def render_best_winner_card(best: Dict[str, Any], total_compared: int = 1) -> None:
    """Render a prominent spotlight card for the #1 Best Match comparing Distance, Rating, and Reviews."""
    if not best:
        return

    name = html.escape(str(best.get("name", "Top Pick")))
    cat = html.escape(str(best.get("category", "")))
    area = html.escape(str(best.get("area", "")))
    city = html.escape(str(best.get("city", "")))
    loc = f"{area}, {city}" if area and city else (city or area or "India")
    dist = best.get("distance_km")
    dist_txt = f"{float(dist):.2f} km away" if dist is not None else "City match"
    rating = float(best.get("rating", 0.0) or 0.0)
    rev_cnt = int(best.get("review_count", 0) or 0)
    pos_pct = float(best.get("positive_percent", best.get("sentiment_score", 0.0)) or 0.0)
    score = float(best.get("recommendation_score", 0.0) or 0.0)
    price = html.escape(str(best.get("price_range") or "Pricing varies"))
    reason = best.get("explanation", {}).get("main_explanation") or f"Top overall balance of proximity, {rating:.1f}★ rating, and {rev_cnt:,} customer reviews."
    reason_clean = html.escape(reason.replace("**", ""))

    st.markdown(
        f"""
        <div class='best-winner-card'>
            <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;'>
                <div>
                    <span class='rank-badge top'>🏆 #1 BEST OVERALL PICK</span>
                    <span style='color:#9AA3B2; font-size:0.82rem; margin-left:8px;'>
                        Out of {total_compared} matched places (Distance + Rating + Reviews)
                    </span>
                </div>
                <span class='score-badge score-excellent'>Match Score: {score:.1f}%</span>
            </div>
            <div style='font-size:1.6rem; font-weight:800; color:#FFFFFF; margin-top:0.7rem;'>
                {name} <span class='business-card-category' style='vertical-align:middle; margin-left:6px;'>{cat}</span>
            </div>
            <div style='color:#B4B8FF; font-size:0.92rem; margin-top:0.25rem;'>📍 {loc}</div>
            <div class='metric-pill-row' style='margin-top:0.8rem;'>
                <span class='metric-pill dist'>📏 {dist_txt}</span>
                <span class='metric-pill rating'>⭐ {rating:.1f} / 5.0 Rating</span>
                <span class='metric-pill review'>💬 {rev_cnt:,} Reviews · {pos_pct:.0f}% Positive</span>
                <span class='metric-pill price'>💰 {price}</span>
            </div>
            <div style='color:#D1D5DB; font-size:0.88rem; margin-top:0.65rem; line-height:1.5;'>
                💡 {reason_clean}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
