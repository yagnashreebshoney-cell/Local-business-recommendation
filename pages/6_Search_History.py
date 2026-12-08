"""
pages/6_Search_History.py - Search History & Query Analytics
============================================================
Allows users to review their previous search queries, re-run past searches,
inspect detected NLP filter parameters, view personal query analytics,
and explore community-wide trending topics.
"""

import os
import sys
import html
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from datetime import datetime

# ---------------------------------------------------------------------------
# Path & Environment Setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Module Imports
# ---------------------------------------------------------------------------
from modules.search_engine import (
    get_search_history,
    get_popular_searches,
    get_trending_categories,
    clear_search_history,
)
from database.db import SessionLocal
from database import models
from utils.helpers import show_empty_state

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="📋 Search History | LocalLens",
    page_icon="📋",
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
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if "user" not in st.session_state:
    st.session_state["user"] = None

# ---------------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class='hero-banner' style='padding: 2rem 1.5rem; margin-bottom: 1.5rem;'>
    <div style='font-size: 2.5rem; margin-bottom: 0.3rem;'>📋 Search History & Trends</div>
    <div class='hero-subtitle'>
        Audit your previous search inquiries, analyze your discovery patterns, and explore trending categories.
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Authentication Verification
# ---------------------------------------------------------------------------
is_authenticated = st.session_state.get("logged_in") and st.session_state.get("user")

if not is_authenticated:
    st.info("ℹ️ Please log in to view your personal search history, re-run previous searches, and access query analytics.")

    col_login, _ = st.columns([1, 1])
    with col_login:
        with st.form("history_quick_login"):
            st.markdown("### 🔑 Sign In")
            username = st.text_input("Username", placeholder="e.g. admin or your username")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Sign In", use_container_width=True, type="primary")

        if submit:
            if username and password:
                try:
                    from modules.authentication import login_user
                    res = login_user(username, password)
                    if res.get("success"):
                        st.session_state["logged_in"] = True
                        st.session_state["user"] = res["user"]
                        st.session_state["role"] = res["user"].get("role", "user")
                        st.success(f"Welcome back, {username}!")
                        st.rerun()
                    else:
                        st.error(f"❌ {res.get('message', 'Login failed')}")
                except Exception as e:
                    st.error(f"Login error: {e}")
            else:
                st.warning("Please provide username and password.")

    # Show global trending searches even to unauthenticated guests
    st.markdown("---")
    st.markdown("### 🔥 Community Trending Searches")
    with SessionLocal() as session:
        popular_searches = get_popular_searches(session=session, SearchHistoryModel=models.SearchHistory, limit=8)

    if popular_searches:
        badge_html = "".join([
            f"<span class='facility-badge' style='font-size: 0.9rem; padding: 6px 14px; margin: 4px; display: inline-block;'>"
            f"🔍 {html.escape(str(item['query']))} ({item['count']})</span>"
            for item in popular_searches
        ])
        st.markdown(f"<div>{badge_html}</div>", unsafe_allow_html=True)
    else:
        st.caption("No community search trends recorded yet.")

    st.stop()

# User is authenticated
current_user = st.session_state.get("user", {})
user_id = current_user.get("id")
username = current_user.get("username", "User")

# ---------------------------------------------------------------------------
# Fetch User Search History
# ---------------------------------------------------------------------------
with SessionLocal() as session:
    history = get_search_history(
        user_id=user_id,
        session=session,
        SearchHistoryModel=models.SearchHistory,
        limit=50,
    )
    popular_searches = get_popular_searches(
        session=session,
        SearchHistoryModel=models.SearchHistory,
        limit=10,
    )
    trending_cats = get_trending_categories(
        session=session,
        SearchHistoryModel=models.SearchHistory,
        limit=8,
    )

# ---------------------------------------------------------------------------
# Section 1: Quick Re-Search Chips (Last 3 Searches)
# ---------------------------------------------------------------------------
if history:
    last_3 = history[:3]
    st.markdown("### ⚡ Quick Re-Search")
    st.caption("Click any recent query to load it into your active search session:")
    
    chip_cols = st.columns(len(last_3) + 1)
    for idx, item in enumerate(last_3):
        with chip_cols[idx]:
            btn_label = f"🔍 {item['query'][:25]}..." if len(item['query']) > 25 else f"🔍 {item['query']}"
            if st.button(btn_label, key=f"quick_chip_{item['id']}", use_container_width=True):
                st.session_state["last_query"] = item["query"]
                st.session_state.pop("last_executed_query", None)
                try:
                    st.switch_page("pages/3_Recommendations.py")
                except Exception:
                    st.info(f"Query '{item['query']}' is ready. Open the Recommendations page to see results.")

    st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 2: Recent Search Records & Management
# ---------------------------------------------------------------------------
st.markdown("### 🕒 Recent Inquiries")

if not history:
    show_empty_state(
        message="No search history found! Try searching for cafes, restaurants, or gyms in the Search bar.",
        icon="📋",
    )
else:
    # Summary & Clear History Button
    col_hist_info, col_clear_btn = st.columns([4, 1])
    with col_hist_info:
        st.markdown(f"Displaying **{len(history)} recent searches** for **{username}**:")
    with col_clear_btn:
        if st.button("🗑️ Clear My History", use_container_width=True):
            with SessionLocal() as session:
                clear_search_history(user_id=user_id, session=session, SearchHistoryModel=models.SearchHistory)
            st.toast("Search history cleared.")
            st.rerun()

    # Build history display list
    for item in history:
        qid = item["id"]
        q_text = item["query"]
        q_safe = html.escape(q_text)
        cat = html.escape(str(item["category"]))
        city = html.escape(str(item["city"]))
        res_count = item["results_count"]
        timestamp_str = item["timestamp"]

        with st.container():
            st.markdown(f"""
            <div class='business-card' style='padding: 1rem 1.2rem; margin-bottom: 0.6rem;'>
                <div style='display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;'>
                    <span style='font-size: 1.15rem; font-weight: 700; color: #FFFFFF;'>"{q_safe}"</span>
                    <span style='font-size: 0.8rem; color: #9AA3B2;'>🕒 {timestamp_str}</span>
                </div>
                <div style='margin-top: 0.4rem; font-size: 0.88rem; color: #B4B8FF;'>
                    🏷️ <b>Category:</b> {cat} &nbsp;|&nbsp; 
                    📍 <b>City:</b> {city} &nbsp;|&nbsp; 
                    📊 <b>Matches Found:</b> {res_count}
                </div>
            </div>
            """, unsafe_allow_html=True)

            act_col1, _ = st.columns([2, 5])
            with act_col1:
                if st.button("🔁 Re-run Search", key=f"rerun_{qid}", use_container_width=True):
                    st.session_state["last_query"] = q_text
                    st.session_state.pop("last_executed_query", None)
                    try:
                        st.switch_page("pages/3_Recommendations.py")
                    except Exception:
                        st.info(f"Query '{q_text}' is ready. Open the Recommendations page to see results.")

            st.markdown("<hr style='margin: 8px 0 14px 0; border: none; border-top: 1px solid rgba(108,99,255,0.15);'>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Section 3: Personal Search Analytics
# ---------------------------------------------------------------------------
if history:
    st.markdown("---")
    st.markdown("## 📊 Personal Search Analytics")

    # Extract analytics data
    categories = [item["category"] for item in history if item["category"] != "All Categories"]
    cities = [item["city"] for item in history if item["city"] != "All Cities"]
    
    # Dates for frequency
    dates = []
    for item in history:
        raw_dt = item.get("created_at")
        if raw_dt:
            dates.append(raw_dt.strftime("%Y-%m-%d"))

    stat_col1, stat_col2 = st.columns(2)

    with stat_col1:
        st.markdown("#### Most Explored Categories")
        if categories:
            cat_counts = Counter(categories)
            cat_df = pd.DataFrame(cat_counts.items(), columns=["Category", "Searches"]).sort_values("Searches", ascending=True)
            
            fig_cat = px.bar(
                cat_df,
                x="Searches",
                y="Category",
                orientation="h",
                color_discrete_sequence=["#6C63FF"],
            )
            fig_cat.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED"),
                xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                margin=dict(l=10, r=10, t=10, b=30),
                height=260,
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.caption("No specific categories detected in queries yet.")

    with stat_col2:
        st.markdown("#### Top Searched Cities")
        if cities:
            city_counts = Counter(cities)
            city_df = pd.DataFrame(city_counts.items(), columns=["City", "Searches"]).sort_values("Searches", ascending=True)
            
            fig_city = px.bar(
                city_df,
                x="Searches",
                y="City",
                orientation="h",
                color_discrete_sequence=["#43E97B"],
            )
            fig_city.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED"),
                xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                margin=dict(l=10, r=10, t=10, b=30),
                height=260,
            )
            st.plotly_chart(fig_city, use_container_width=True)
        else:
            st.caption("No specific cities detected in queries yet.")

    # Search frequency over time
    if dates:
        st.markdown("#### Search Frequency Over Time")
        date_counts = Counter(dates)
        date_df = pd.DataFrame(sorted(date_counts.items()), columns=["Date", "Searches"])
        
        fig_time = px.line(
            date_df,
            x="Date",
            y="Searches",
            markers=True,
            color_discrete_sequence=["#FF6584"],
        )
        fig_time.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8EAED"),
            xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
            yaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
            margin=dict(l=10, r=10, t=10, b=30),
            height=260,
        )
        st.plotly_chart(fig_time, use_container_width=True)

# ---------------------------------------------------------------------------
# Section 4: Community-Wide Trending Searches & Topics
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("## 🔥 Community-Wide Trends (Anonymized)")
st.caption("Discover what fellow LocalLens users are exploring across Indian cities:")

trend_col1, trend_col2 = st.columns(2)

with trend_col1:
    st.markdown("#### Most Common Search Inquiries")
    if popular_searches:
        badges = "".join([
            f"<span class='facility-badge' style='font-size: 0.9rem; padding: 6px 14px; margin: 4px; display: inline-block;'>"
            f"🔍 {html.escape(str(item['query']))} ({item['count']})</span>"
            for item in popular_searches
        ])
        st.markdown(f"<div>{badges}</div>", unsafe_allow_html=True)
    else:
        st.caption("No community search data available yet.")

with trend_col2:
    st.markdown("#### High-Demand Categories")
    if trending_cats:
        cat_badges = "".join([
            f"<span class='facility-badge' style='background: rgba(67, 233, 123, 0.15); border-color: rgba(67, 233, 123, 0.4); color: #43E97B; font-size: 0.9rem; padding: 6px 14px; margin: 4px; display: inline-block;'>"
            f"🏷️ {cat} ({cnt})</span>"
            for cat, cnt in trending_cats.items()
        ])
        st.markdown(f"<div>{cat_badges}</div>", unsafe_allow_html=True)
    else:
        st.caption("No high-demand category records found.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9AA3B2; font-size:0.8rem;'>
    📋 <b>LocalLens Query Intelligence & Search Engine</b> &nbsp;|&nbsp;
    Logged in as <b>{0}</b>
</div>
""".format(username), unsafe_allow_html=True)
