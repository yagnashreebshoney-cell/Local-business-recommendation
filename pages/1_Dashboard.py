import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from sqlalchemy import func

from modules.business_manager import get_business_statistics, get_all_businesses, get_business_reviews
from modules.sentiment_analysis import analyze_business_reviews
from utils.helpers import create_category_chart, create_sentiment_donut_chart, create_rating_bar_chart
from database.db import SessionLocal
from database import models

# Page config (must be first Streamlit call)
st.set_page_config(page_title="📊 Dashboard | LocalLens", page_icon="📊", layout="wide")


def load_css():
    css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

# Auth check for protected pages
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None
    st.session_state.role = "guest"

# ---------------------------------------------------------------------------
# Header Section
# ---------------------------------------------------------------------------
st.markdown("# 📊 Analytics Dashboard")
st.markdown(
    "<p style='color:#9AA3B2; font-size:1.05rem; margin-top:-10px;'>"
    "Real-time ecosystem metrics, business category coverage, star rating distributions, and NLP review sentiment analysis."
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Data Fetching
# ---------------------------------------------------------------------------
stats = get_business_statistics()
total_businesses = stats.get("total_businesses", 0)

with SessionLocal() as db:
    total_users = db.query(func.count(models.User.id)).scalar() or 0
    now = datetime.utcnow()
    start_of_month = datetime(now.year, now.month, 1)
    businesses_this_month = (
        db.query(func.count(models.Business.id))
        .filter(models.Business.created_at >= start_of_month)
        .scalar()
        or 0
    )
    all_reviews = db.query(models.Review).all()
    recent_businesses = (
        db.query(models.Business)
        .order_by(models.Business.created_at.desc())
        .limit(5)
        .all()
    )

if total_businesses == 0:
    st.info("ℹ️ No businesses found in the database. Please initialize or seed the database from the home page.")
    st.stop()

# ---------------------------------------------------------------------------
# Row 1: Primary Metric Cards
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 1.8rem; margin-bottom: 0.2rem;'>🏢</div>
        <div class='stat-number'>{total_businesses:,}</div>
        <div class='stat-label'>Total Businesses</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 1.8rem; margin-bottom: 0.2rem;'>💬</div>
        <div class='stat-number'>{stats.get('total_reviews', 0):,}</div>
        <div class='stat-label'>Total Reviews</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 1.8rem; margin-bottom: 0.2rem;'>⭐</div>
        <div class='stat-number'>{stats.get('average_rating', 0.0):.1f}</div>
        <div class='stat-label'>Average Rating</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 1.8rem; margin-bottom: 0.2rem;'>👥</div>
        <div class='stat-number'>{total_users:,}</div>
        <div class='stat-label'>Registered Users</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Row 2: Secondary Metric Cards
# ---------------------------------------------------------------------------
cat_dict = stats.get("businesses_by_category", {})
top_category = max(cat_dict, key=cat_dict.get) if cat_dict else "N/A"
top_category_count = cat_dict.get(top_category, 0) if cat_dict else 0
city_dict = stats.get("businesses_by_city", {})
cities_covered = len(city_dict)

s1, s2, s3 = st.columns(3)

with s1:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 0.85rem; color: #9AA3B2; text-transform: uppercase; font-weight: 600;'>🔥 Most Popular Category</div>
        <div style='font-size: 1.6rem; font-weight: 800; color: #6C63FF; margin-top: 6px;'>{top_category}</div>
        <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 2px;'>{top_category_count} establishments registered</div>
    </div>
    """, unsafe_allow_html=True)

with s2:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 0.85rem; color: #9AA3B2; text-transform: uppercase; font-weight: 600;'>📍 Cities Covered</div>
        <div style='font-size: 1.6rem; font-weight: 800; color: #43E97B; margin-top: 6px;'>{cities_covered} Cities</div>
        <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 2px;'>Metro & Tier-1/2 Indian hubs</div>
    </div>
    """, unsafe_allow_html=True)

with s3:
    st.markdown(f"""
    <div class='stat-card'>
        <div style='font-size: 0.85rem; color: #9AA3B2; text-transform: uppercase; font-weight: 600;'>📅 Businesses This Month</div>
        <div style='font-size: 1.6rem; font-weight: 800; color: #FF6584; margin-top: 6px;'>+{businesses_this_month} New</div>
        <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 2px;'>Added in current cycle</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<div style='height: 25px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabs Section
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📈 Business Overview", "⭐ Ratings", "😊 Sentiment"])

# ---------------------------------------------------------------------------
# Tab 1: Business Overview
# ---------------------------------------------------------------------------
with tab1:
    col_cat, col_city = st.columns([3, 2])

    with col_cat:
        st.markdown("### 🏢 Businesses by Category")
        fig_cat = create_category_chart(cat_dict)
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8EAED", family="Inter, sans-serif"),
            xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
            yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_city:
        st.markdown("### 🗺️ Geographic Distribution (Cities)")
        if city_dict:
            city_labels = list(city_dict.keys())
            city_values = list(city_dict.values())
            fig_city = go.Figure(
                data=[
                    go.Pie(
                        labels=city_labels,
                        values=city_values,
                        hole=0.45,
                        textinfo="label+percent",
                        hoverinfo="label+value+percent",
                        marker=dict(
                            colors=px.colors.qualitative.Prism[:len(city_labels)],
                            line=dict(color="#1A1D2E", width=2),
                        ),
                    )
                ]
            )
            fig_city.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED", family="Inter, sans-serif"),
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=-0.25,
                    xanchor="center",
                    x=0.5,
                    font=dict(color="#9AA3B2", size=10),
                ),
                margin=dict(t=30, b=50, l=15, r=15),
                height=380,
            )
            st.plotly_chart(fig_city, use_container_width=True)
        else:
            st.info("No city data available.")

# ---------------------------------------------------------------------------
# Tab 2: Ratings
# ---------------------------------------------------------------------------
with tab2:
    all_businesses = get_all_businesses(active_only=True)
    ratings = [b["rating"] for b in all_businesses if b.get("rating") is not None]

    col_hist, col_top = st.columns([3, 2])

    with col_hist:
        st.markdown("### 📊 Rating Distribution (0.0 - 5.0)")
        if ratings:
            fig_hist = go.Figure(
                data=[
                    go.Histogram(
                        x=ratings,
                        xbins=dict(start=0.0, end=5.0, size=0.5),
                        marker=dict(
                            color="#6C63FF",
                            line=dict(color="#1A1D2E", width=1.5),
                        ),
                    )
                ]
            )
            fig_hist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED", family="Inter, sans-serif"),
                xaxis=dict(
                    title="Star Rating (out of 5)",
                    range=[0.0, 5.2],
                    dtick=0.5,
                    gridcolor="rgba(108,99,255,0.1)",
                ),
                yaxis=dict(
                    title="Number of Businesses",
                    gridcolor="rgba(108,99,255,0.1)",
                ),
                margin=dict(t=30, b=40, l=20, r=20),
                height=380,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No rating data available.")

    with col_top:
        st.markdown("### 🏆 Top 5 Highest Rated Businesses")
        top_rated = stats.get("top_rated_businesses", [])
        if top_rated:
            fig_top = create_rating_bar_chart(top_rated)
            fig_top.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED", family="Inter, sans-serif"),
                xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                height=380,
            )
            st.plotly_chart(fig_top, use_container_width=True)
        else:
            st.info("No top-rated businesses data.")

    # Detailed Table of Top Businesses
    if top_rated:
        st.markdown("#### 📋 Top Establishments Overview")
        top_df = pd.DataFrame([
            {
                "Name": b.get("name"),
                "Category": b.get("category"),
                "City": b.get("city"),
                "Area": b.get("area") or "—",
                "Rating": f"{b.get('rating', 0.0):.1f} ⭐",
                "Reviews": b.get("review_count", 0),
                "Price Tier": b.get("price_range") or "—",
            }
            for b in top_rated
        ])
        st.dataframe(top_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 3: Sentiment
# ---------------------------------------------------------------------------
with tab3:
    st.markdown("### 😊 Customer Review Sentiment Analysis")
    st.markdown(
        "<p style='color:#9AA3B2; font-size:0.9rem; margin-top:-8px;'>"
        "VADER NLP engine evaluates polarity across all customer reviews to identify high-satisfaction businesses."
        "</p>",
        unsafe_allow_html=True,
    )

    review_dicts = [
        {
            "review_text": r.review_text,
            "rating": r.rating,
            "business_id": r.business_id,
            "sentiment_score": r.sentiment_score,
            "sentiment_label": r.sentiment_label,
        }
        for r in all_reviews
    ]

    if review_dicts:
        overall_sentiment = analyze_business_reviews(review_dicts)
        col_donut, col_sentiment_info = st.columns([3, 2])

        with col_donut:
            fig_donut = create_sentiment_donut_chart(overall_sentiment.get("sentiment_distribution", {}))
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED", family="Inter, sans-serif"),
            )
            st.plotly_chart(fig_donut, use_container_width=True)

        with col_sentiment_info:
            st.markdown("#### 🔍 Sentiment Summary")
            st.markdown(f"""
            <div style='background:rgba(26,29,46,0.8); border:1px solid rgba(108,99,255,0.25); border-radius:12px; padding:1.2rem; margin-top:0.5rem;'>
                <div style='color:#E8EAED; font-weight:600; font-size:0.95rem; margin-bottom:0.8rem;'>
                    {overall_sentiment.get('summary', 'Reviews analyzed successfully.')}
                </div>
                <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
                    <span style='color:#43E97B; font-weight:700;'>✅ Positive:</span>
                    <span style='color:#E8EAED;'>{overall_sentiment.get('positive_percent', 0)}% ({overall_sentiment.get('positive_count', 0)} reviews)</span>
                </div>
                <div style='display:flex; justify-content:space-between; margin-bottom:0.5rem;'>
                    <span style='color:#f39c12; font-weight:700;'>⚖️ Neutral:</span>
                    <span style='color:#E8EAED;'>{overall_sentiment.get('neutral_percent', 0)}% ({overall_sentiment.get('neutral_count', 0)} reviews)</span>
                </div>
                <div style='display:flex; justify-content:space-between;'>
                    <span style='color:#FF6584; font-weight:700;'>❌ Negative:</span>
                    <span style='color:#E8EAED;'>{overall_sentiment.get('negative_percent', 0)}% ({overall_sentiment.get('negative_count', 0)} reviews)</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Positive Keywords
            pos_kws = overall_sentiment.get("positive_keywords", [])
            if pos_kws:
                st.markdown("<div style='margin-top:1rem; font-size:0.85rem; color:#9AA3B2;'><b>Top Positive Keywords:</b></div>", unsafe_allow_html=True)
                chips = " ".join([f"<span class='facility-badge' style='background:rgba(67,233,123,0.15);'>{kw}</span>" for kw in pos_kws])
                st.markdown(chips, unsafe_allow_html=True)

            # Negative Keywords
            neg_kws = overall_sentiment.get("negative_keywords", [])
            if neg_kws:
                st.markdown("<div style='margin-top:0.8rem; font-size:0.85rem; color:#9AA3B2;'><b>Common Concerns Mentioned:</b></div>", unsafe_allow_html=True)
                chips = " ".join([f"<span class='facility-badge' style='background:rgba(255,101,132,0.15); color:#FF6584; border-color:rgba(255,101,132,0.3);'>{kw}</span>" for kw in neg_kws])
                st.markdown(chips, unsafe_allow_html=True)

        st.markdown("---")
        # Compute best and worst sentiment businesses
        # Group reviews by business
        biz_scores = {}
        for r in review_dicts:
            bid = r.get("business_id")
            score = r.get("sentiment_score")
            if bid is not None and score is not None:
                biz_scores.setdefault(bid, []).append(score)

        biz_sentiment_list = []
        biz_lookup = {b["id"]: b for b in all_businesses}
        for bid, scores in biz_scores.items():
            if bid in biz_lookup:
                b = biz_lookup[bid]
                avg_score = sum(scores) / len(scores)
                biz_sentiment_list.append({
                    "id": bid,
                    "name": b.get("name"),
                    "category": b.get("category"),
                    "city": b.get("city"),
                    "rating": b.get("rating", 0.0),
                    "review_count": len(scores),
                    "sentiment_score": round(avg_score, 3),
                })

        col_best_sent, col_worst_sent = st.columns(2)

        with col_best_sent:
            st.markdown("#### 🌟 Top Businesses by Review Sentiment")
            best_sentiment = sorted(biz_sentiment_list, key=lambda x: x["sentiment_score"], reverse=True)[:5]
            if best_sentiment:
                df_best = pd.DataFrame([
                    {
                        "Business": item["name"],
                        "Category": item["category"],
                        "City": item["city"],
                        "Rating": f"{item['rating']} ⭐",
                        "Sentiment Score": f"+{item['sentiment_score']:.3f}",
                    }
                    for item in best_sentiment
                ])
                st.dataframe(df_best, use_container_width=True, hide_index=True)
            else:
                st.info("No sentiment rankings available.")

        with col_worst_sent:
            st.markdown("#### ⚠️ Businesses Needing Review Attention")
            worst_sentiment = sorted(biz_sentiment_list, key=lambda x: x["sentiment_score"])[:5]
            if worst_sentiment:
                df_worst = pd.DataFrame([
                    {
                        "Business": item["name"],
                        "Category": item["category"],
                        "City": item["city"],
                        "Rating": f"{item['rating']} ⭐",
                        "Sentiment Score": f"{item['sentiment_score']:.3f}",
                    }
                    for item in worst_sentiment
                ])
                st.dataframe(df_worst, use_container_width=True, hide_index=True)
            else:
                st.info("No low sentiment businesses detected.")
    else:
        st.info("No customer reviews currently logged in the database to run sentiment analysis.")

# ---------------------------------------------------------------------------
# Recent Activity Section
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("### 🕒 Recently Added Businesses")
st.markdown(
    "<p style='color:#9AA3B2; font-size:0.9rem; margin-top:-8px;'>"
    "Latest entries saved to the LocalLens ecosystem directory."
    "</p>",
    unsafe_allow_html=True,
)

if recent_businesses:
    recent_df = pd.DataFrame([
        {
            "Business Name": b.name,
            "Category": b.category,
            "City": b.city,
            "Area": b.area or "—",
            "Star Rating": f"{b.rating:.1f} ⭐",
            "Price Range": b.price_range or "—",
            "Added On": b.created_at.strftime("%b %d, %Y") if b.created_at else "—",
        }
        for b in recent_businesses
    ])
    st.dataframe(recent_df, use_container_width=True, hide_index=True)
else:
    st.info("No recent businesses found.")
