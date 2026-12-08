"""
pages/4_Compare_Businesses.py - LocalLens Business Comparison Tool
==================================================================
Allows side-by-side comparison of up to 3 businesses across ratings,
price points, customer sentiment analysis, facilities, and visual radar profiles.
"""

import os
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Path & Environment Setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Module Imports
# ---------------------------------------------------------------------------
from modules.comparison import (
    compare_businesses,
    create_radar_chart,
    create_comparison_table,
    create_comparison_bar_chart,
)
from modules.sentiment_analysis import analyze_business_reviews
from utils.helpers import create_sentiment_donut_chart, display_rating_stars
from modules.business_manager import get_all_businesses, get_business_reviews
from database.db import SessionLocal
from database import models

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="⚖️ Compare Businesses | LocalLens",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS Loader
# ---------------------------------------------------------------------------
def load_css():
    css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

load_css()

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "compare_list" not in st.session_state:
    st.session_state["compare_list"] = []

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "user" not in st.session_state:
    st.session_state["user"] = None

# ---------------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class='hero-banner' style='padding: 2rem 1.5rem; margin-bottom: 1.5rem;'>
    <div style='font-size: 2.5rem; margin-bottom: 0.3rem;'>⚖️ Business Comparison Tool</div>
    <div class='hero-subtitle'>
        Compare up to 3 businesses side by side on ratings, customer sentiment, price range, and amenities.
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Fetch all active businesses for selection
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60)
def fetch_business_options():
    try:
        with SessionLocal() as session:
            rows = (
                session.query(models.Business.id, models.Business.name, models.Business.city, models.Business.category)
                .filter(models.Business.is_active == True)
                .order_by(models.Business.name.asc())
                .all()
            )
            return rows
    except Exception as e:
        st.error(f"Error loading businesses: {e}")
        return []

all_businesses = fetch_business_options()

if not all_businesses:
    st.warning("⚠️ No active businesses found in the database.")
    st.stop()

# Build mapping of display label -> business_id
# Label format: "Name — Category (City)"
biz_options = {"None": None}
id_to_label = {}
for bid, bname, bcity, bcat in all_businesses:
    label = f"{bname} — {bcat} ({bcity})"
    biz_options[label] = bid
    id_to_label[bid] = label

# ---------------------------------------------------------------------------
# Session State Compare List Notification & Controls
# ---------------------------------------------------------------------------
# Convert old dictionary entries into business IDs.
compare_ids_from_session = []

for item in st.session_state.get("compare_list", []):
    bid = item.get("id") if isinstance(item, dict) else item

    if bid in id_to_label and bid not in compare_ids_from_session:
        compare_ids_from_session.append(bid)

# Store only valid business IDs.
st.session_state["compare_list"] = compare_ids_from_session
    
if compare_ids_from_session:
    col_msg, col_clr = st.columns([4, 1])
    with col_msg:
        st.info(
            f"📌 You have **{len(compare_ids_from_session)} business(es)** queued in your compare list: "
            + ", ".join([f"**{id_to_label[bid].split(' — ')[0]}**" for bid in compare_ids_from_session[:3]])
        )
    with col_clr:
        if st.button("🗑️ Clear Compare List", use_container_width=True):
            st.session_state["compare_list"] = []
            st.rerun()

# Determine initial selections
default_labels = ["None", "None", "None"]
for i, bid in enumerate(compare_ids_from_session[:3]):
    if bid in id_to_label:
        default_labels[i] = id_to_label[bid]

# ---------------------------------------------------------------------------
# Business Selection Section
# ---------------------------------------------------------------------------
st.markdown("### 🔍 Select Establishments to Compare")

option_keys = list(biz_options.keys())

col1, col2, col3 = st.columns(3)

def get_index_or_zero(label):
    return option_keys.index(label) if label in option_keys else 0

with col1:
    st.markdown("**Business 1**")
    sel1 = st.selectbox(
        "Business 1",
        options=option_keys,
        index=get_index_or_zero(default_labels[0]),
        label_visibility="collapsed",
        key="compare_sel_1",
    )

with col2:
    st.markdown("**Business 2**")
    sel2 = st.selectbox(
        "Business 2",
        options=option_keys,
        index=get_index_or_zero(default_labels[1]),
        label_visibility="collapsed",
        key="compare_sel_2",
    )

with col3:
    st.markdown("**Business 3** *(Optional)*")
    sel3 = st.selectbox(
        "Business 3",
        options=option_keys,
        index=get_index_or_zero(default_labels[2]),
        label_visibility="collapsed",
        key="compare_sel_3",
    )

# Selected IDs
chosen_labels = [s for s in [sel1, sel2, sel3] if s and s != "None"]
selected_ids = [biz_options[lbl] for lbl in chosen_labels if biz_options.get(lbl) is not None]

# Deduplicate
unique_selected_ids = list(dict.fromkeys(selected_ids))

col_btn, col_hint = st.columns([1, 4])
with col_btn:
    compare_clicked = st.button("⚖️ Compare Now", use_container_width=True, type="primary")

with col_hint:
    if len(unique_selected_ids) < 2:
        st.caption("ℹ️ Please select at least **2 distinct businesses** above to perform a side-by-side comparison.")

# ---------------------------------------------------------------------------
# Comparison Execution
# ---------------------------------------------------------------------------
if (compare_clicked or (len(unique_selected_ids) >= 2 and default_labels[0] != "None" and default_labels[1] != "None")):
    if len(unique_selected_ids) < 2:
        st.warning("⚠️ Please select at least two different businesses to compare.")
    else:
        with st.spinner("Analyzing business metrics, customer sentiment, and radar profiles..."):
            with SessionLocal() as session:
                businesses = compare_businesses(
                    unique_selected_ids,
                    session=session,
                    BusinessModel=models.Business,
                    ReviewModel=models.Review,
                )

        if not businesses or len(businesses) < 2:
            st.error("Failed to load details for the selected businesses. Please check database connectivity.")
        else:
            st.markdown("---")

            # ---------------------------------------------------------------
            # 1. Winner Badges
            # ---------------------------------------------------------------
            st.markdown("## 🏆 Standout Highlights")
            
            # Best Rating
            best_rating_biz = max(businesses, key=lambda b: float(b.get("rating", 0.0) or 0.0))
            # Best Sentiment
            best_sentiment_biz = max(businesses, key=lambda b: float(b.get("sentiment_score", 0.0) or 0.0))
            # Best Value (lowest price_min > 0, fallback to lowest price_max or rating/price)
            priced_biz = [b for b in businesses if b.get("price_min") and b.get("price_min") > 0]
            if priced_biz:
                best_value_biz = min(priced_biz, key=lambda b: b.get("price_min"))
            else:
                best_value_biz = businesses[0]

            win_col1, win_col2, win_col3 = st.columns(3)

            with win_col1:
                st.markdown(f"""
                <div class='stat-card' style='border-color: rgba(67, 233, 123, 0.4);'>
                    <div style='font-size: 1.8rem;'>⭐</div>
                    <div class='stat-label'>Best Customer Rating</div>
                    <div style='font-size: 1.25rem; font-weight: 800; color: #43E97B; margin-top: 0.3rem;'>
                        {best_rating_biz.get('name', 'N/A')}
                    </div>
                    <div style='font-size: 0.85rem; color: #9AA3B2; margin-top: 0.2rem;'>
                        {best_rating_biz.get('rating', 0.0):.1f} / 5.0 ⭐ ({best_rating_biz.get('review_count', 0)} reviews)
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with win_col2:
                st.markdown(f"""
                <div class='stat-card' style='border-color: rgba(108, 99, 255, 0.4);'>
                    <div style='font-size: 1.8rem;'>💰</div>
                    <div class='stat-label'>Best Value / Budget</div>
                    <div style='font-size: 1.25rem; font-weight: 800; color: #B4B8FF; margin-top: 0.3rem;'>
                        {best_value_biz.get('name', 'N/A')}
                    </div>
                    <div style='font-size: 0.85rem; color: #9AA3B2; margin-top: 0.2rem;'>
                        {best_value_biz.get('price_range', 'Budget Friendly') or 'Affordable'}
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with win_col3:
                st.markdown(f"""
                <div class='stat-card' style='border-color: rgba(255, 101, 132, 0.4);'>
                    <div style='font-size: 1.8rem;'>❤️</div>
                    <div class='stat-label'>Best Customer Sentiment</div>
                    <div style='font-size: 1.25rem; font-weight: 800; color: #FF6584; margin-top: 0.3rem;'>
                        {best_sentiment_biz.get('name', 'N/A')}
                    </div>
                    <div style='font-size: 0.85rem; color: #9AA3B2; margin-top: 0.2rem;'>
                        {best_sentiment_biz.get('positive_pct', 0.0):.0f}% Positive Reviews ({best_sentiment_biz.get('sentiment_score', 0.0):+.2f})
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # ---------------------------------------------------------------
            # 2. Side-by-Side Metric Cards
            # ---------------------------------------------------------------
            st.markdown("## 📊 Side-by-Side Metrics")

            metric_cols = st.columns(len(businesses))
            for idx, (b, m_col) in enumerate(zip(businesses, metric_cols)):
                with m_col:
                    price_display = b.get("price_range") or (
                        f"₹{b.get('price_min')} - ₹{b.get('price_max')}"
                        if b.get("price_min") and b.get("price_max")
                        else "Pricing varies"
                    )
                    sent_pct = b.get("positive_pct", 0.0)
                    
                    st.markdown(f"""
                    <div class='business-card' style='height: 100%;'>
                        <div class='business-card-category'>{b.get('category', 'Establishment')}</div>
                        <div class='business-card-title' style='margin-top: 0.5rem;'>{b.get('name', 'N/A')}</div>
                        <div class='business-card-location'>📍 {b.get('area', '')}{', ' if b.get('area') else ''}{b.get('city', '')}</div>
                        
                        <div style='margin-top: 1rem; padding-top: 0.8rem; border-top: 1px solid rgba(108, 99, 255, 0.2);'>
                            <div style='display: flex; justify-content: space-between; margin-bottom: 0.4rem;'>
                                <span style='color: #9AA3B2; font-size: 0.85rem;'>Rating:</span>
                                <span style='font-weight: 700; color: #43E97B;'>{b.get('rating', 0.0):.1f} ⭐ ({b.get('review_count', 0)})</span>
                            </div>
                            <div style='display: flex; justify-content: space-between; margin-bottom: 0.4rem;'>
                                <span style='color: #9AA3B2; font-size: 0.85rem;'>Price Tier:</span>
                                <span style='font-weight: 600; color: #B4B8FF;'>{price_display}</span>
                            </div>
                            <div style='display: flex; justify-content: space-between; margin-bottom: 0.4rem;'>
                                <span style='color: #9AA3B2; font-size: 0.85rem;'>Sentiment:</span>
                                <span style='font-weight: 700; color: #43E97B;'>{sent_pct:.0f}% Positive</span>
                            </div>
                            <div style='display: flex; justify-content: space-between;'>
                                <span style='color: #9AA3B2; font-size: 0.85rem;'>Hours:</span>
                                <span style='font-size: 0.8rem; color: #E8EAED;'>{b.get('opening_hours', 'N/A') or 'N/A'}</span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # ---------------------------------------------------------------
            # 3. Visual Radar Chart & Rating Bar Chart
            # ---------------------------------------------------------------
            st.markdown("---")
            st.markdown("## 🕸️ Multi-Dimensional Radar Comparison")

            chart_col1, chart_col2 = st.columns([1, 1])

            with chart_col1:
                st.markdown("#### Comprehensive Radar Profile")
                st.caption("Normalized comparison across 5 operational dimensions (scale 0-100)")
                radar_fig = create_radar_chart(businesses)
                st.plotly_chart(radar_fig, use_container_width=True)

            with chart_col2:
                st.markdown("#### Rating & Sentiment Overview")
                st.caption("Star rating and positive sentiment breakdown")
                bar_fig = create_comparison_bar_chart(businesses)
                st.plotly_chart(bar_fig, use_container_width=True)

            # ---------------------------------------------------------------
            # 4. Sentiment Donut Charts Side by Side
            # ---------------------------------------------------------------
            st.markdown("---")
            st.markdown("## 😊 Customer Sentiment Analysis")
            st.caption("Customer review polarity breakdown derived from natural language feedback via VADER")

            donut_cols = st.columns(len(businesses))
            for idx, (b, d_col) in enumerate(zip(businesses, donut_cols)):
                with d_col:
                    st.markdown(f"<div style='text-align:center; font-weight:700; color:#E8EAED;'>{b.get('name')}</div>", unsafe_allow_html=True)
                    sent_data = b.get("sentiment", {}).get("sentiment_distribution", {"Positive": 1, "Neutral": 0, "Negative": 0})
                    fig = create_sentiment_donut_chart(sent_data)
                    fig.update_layout(height=260, title="")
                    st.plotly_chart(fig,
                    use_container_width=True,
                    key=f"sentiment_donut_{idx}")

                    
            # ---------------------------------------------------------------
            # 5. Detailed Comparison Table
            # ---------------------------------------------------------------
            st.markdown("---")
            st.markdown("## 📋 Comprehensive Feature Comparison Table")
            
            table_df = create_comparison_table(businesses)
            st.dataframe(table_df, use_container_width=True)

            # Action buttons for comparison results
            st.markdown("<br>", unsafe_allow_html=True)
            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                # CSV Download of comparison
                csv_data = table_df.to_csv().encode("utf-8")
                st.download_button(
                    label="📥 Download Comparison as CSV",
                    data=csv_data,
                    file_name="locallens_comparison.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with btn_col2:
                if st.button("🔄 Reset Comparison", use_container_width=True):
                    st.session_state["compare_list"] = []
                    st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9AA3B2; font-size:0.8rem;'>
    ⚖️ <b>LocalLens Business Comparison Tool</b> &nbsp;|&nbsp;
    Data updated continuously from customer reviews and verified listings.
</div>
""", unsafe_allow_html=True)
