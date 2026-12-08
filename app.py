"""
app.py - LocalLens: AI-Powered Local Business Discovery
========================================================
Main Streamlit entry point.

Flow:
1. Login / Register first (attractive glassmorphism auth gate)
2. After login, unlock the full Search & Distance-Rating-Review Comparison Studio
"""

import os
import sys
import html
import logging
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so all imports work
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Logging setup (do this before other imports)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Streamlit page config (MUST be first st call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LocalLens - AI Business Discovery",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "LocalLens v2.0 — Explainable Distance, Rating & Review AI Recommender",
    },
)


def load_css():
    css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_css()


# ---------------------------------------------------------------------------
# Initialize Database (runs once on first startup)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="🚀 Initializing LocalLens database...")
def initialize_app():
    """
    Initialize the database: create tables, seed the demo dataset,
    and ensure default admin exists.
    """
    try:
        from database.db import init_db, SessionLocal
        from database import models
        import database.seed_data as seeder

        init_db()
        with SessionLocal() as session:
            summary = seeder.seed_database(session, models)
            logger.info(f"App initialization complete: {summary}")
        return {"status": "ok", "summary": summary}
    except Exception as e:
        logger.error(f"Database initialization failed: {e}", exc_info=True)
        return {"status": "error", "message": str(e)}


init_result = initialize_app()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session():
    defaults = {
        "logged_in": False,
        "user": None,
        "role": "guest",
        "search_results": [],
        "last_query": "",
        "compare_list": [],
        "home_results": [],
        "home_search_meta": {},
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div style='text-align:center; padding: 1rem 0 1.2rem 0;'>
                <div style='font-size:2.8rem;'>🔍</div>
                <div style='font-size:1.45rem; font-weight:900;
                            background:linear-gradient(135deg,#6C63FF,#FF6584,#43E97B);
                            -webkit-background-clip:text;
                            -webkit-text-fill-color:transparent;'>
                    LocalLens
                </div>
                <div style='font-size:0.75rem; color:#9AA3B2; margin-top:0.2rem;'>
                    Distance · Rating · Review AI
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        if st.session_state.logged_in:
            user = st.session_state.user or {}
            role_badge = "🛡️ Admin" if st.session_state.role == "admin" else "👤 Member"
            st.markdown(
                f"""
                <div style='background:rgba(108,99,255,0.12); border:1px solid rgba(108,99,255,0.35);
                            border-radius:12px; padding:0.8rem; margin-bottom:0.8rem;'>
                    <div style='font-weight:700; color:#E8EAED;'>👋 {html.escape(str(user.get('username', 'User')))}</div>
                    <div style='font-size:0.8rem; color:#43E97B; margin-top:2px;'>{role_badge} · Signed In</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("🚪 Logout", use_container_width=True):
                try:
                    from modules.authentication import logout
                    logout()
                except Exception:
                    st.session_state.logged_in = False
                    st.session_state.user = None
                    st.session_state.role = "guest"
                st.session_state.home_results = []
                st.session_state.search_results = []
                st.rerun()

            st.divider()
            st.markdown("### 📂 Quick Explore")
            st.page_link("app.py", label="Home", icon="🏠")
            st.page_link("pages/1_Dashboard.py", label="Dashboard", icon="📊")
            st.page_link("pages/2_Discover_Businesses.py", label="Discover Businesses", icon="🔍")
            st.page_link("pages/3_Recommendations.py", label="Recommendations", icon="🤖")
            st.page_link("pages/4_Compare_Businesses.py", label="Compare Businesses", icon="⚖️")
            st.page_link("pages/5_Favourites.py", label="Favourites", icon="❤️")
            st.page_link("pages/6_Search_History.py", label="Search History", icon="📋")
            if st.session_state.role == "admin":
                st.page_link("pages/7_Admin_Dashboard.py", label="Admin Dashboard", icon="🛡️")
        else:
            st.markdown(
                """
                <div style='background:rgba(255,101,132,0.1); border:1px solid rgba(255,101,132,0.28);
                            border-radius:12px; padding:0.85rem; text-align:center;'>
                    <div style='font-weight:700; color:#E8EAED; font-size:0.9rem;'>🔒 Sign In Required</div>
                    <div style='font-size:0.78rem; color:#9AA3B2; margin-top:4px;'>
                        Log in on the main screen to search businesses and compare distance, ratings &amp; reviews.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        if init_result.get("status") == "ok":
            st.markdown(
                "<div style='font-size:0.75rem; color:#43E97B; text-align:center;'>"
                "✅ Demo dataset loaded"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.error("⚠️ Database initialization error")


render_sidebar()


# ---------------------------------------------------------------------------
# GATE 1: Login First Screen (when NOT logged in)
# ---------------------------------------------------------------------------
if not st.session_state.logged_in:
    from utils.helpers import render_login_gate

    render_login_gate(
        title="Welcome to LocalLens",
        subtitle="Sign in with your account to search local places across India and automatically compare distance, star ratings, and customer reviews to find the best option.",
        key_prefix="home_gate",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style='text-align:center; color:#9AA3B2; font-size:0.82rem; padding:0.5rem;'>
            🔍 <b>LocalLens</b> &nbsp;|&nbsp; Distance-aware ranking + Ratings + VADER Reviews
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# GATE 2: Post-Login Search & Best-Match Comparison Studio
# ---------------------------------------------------------------------------
from config import CATEGORIES, INDIAN_CITIES
from modules.business_manager import get_business_statistics
from modules.search_engine import natural_language_search
from modules.personalization import add_favourite, is_favourite, remove_favourite
from utils.helpers import (
    display_rating_stars,
    format_facilities_badges,
    render_best_winner_card,
)
from utils.location_utils import get_city_areas, display_map_in_streamlit

user = st.session_state.user or {}
user_id = user.get("id")
username = user.get("username", "User")
stats = get_business_statistics()

# Hero Header
st.markdown(
    f"""
    <div class='hero-banner' style='padding: 1.8rem 2rem; margin-bottom: 1.25rem; text-align:left;'>
        <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;'>
            <div>
                <div style='font-size:0.82rem; font-weight:700; color:#43E97B; text-transform:uppercase; letter-spacing:0.8px;'>
                    ✨ Personalized Discovery Unlocked
                </div>
                <div class='hero-title' style='font-size:2.3rem; margin:0.2rem 0;'>
                    Welcome back, {html.escape(str(username))}!
                </div>
                <div style='color:#C7CEDB; font-size:0.98rem;'>
                    Search what you need below — we compare <b>Distance (km)</b>, <b>Star Rating</b>, and <b>Customer Reviews</b> to surface the best match.
                </div>
            </div>
            <div style='display:flex; gap:10px; flex-wrap:wrap;'>
                <div class='stat-card' style='padding:0.7rem 1.1rem; min-width:110px;'>
                    <div class='stat-number' style='font-size:1.5rem;'>{stats.get('total_businesses', 0)}</div>
                    <div class='stat-label' style='font-size:0.7rem;'>Places</div>
                </div>
                <div class='stat-card' style='padding:0.7rem 1.1rem; min-width:110px;'>
                    <div class='stat-number' style='font-size:1.5rem;'>{len(stats.get('businesses_by_city', {}))}</div>
                    <div class='stat-label' style='font-size:0.7rem;'>Cities</div>
                </div>
                <div class='stat-card' style='padding:0.7rem 1.1rem; min-width:110px;'>
                    <div class='stat-number' style='font-size:1.5rem;'>{stats.get('total_reviews', 0)}</div>
                    <div class='stat-label' style='font-size:0.7rem;'>Reviews</div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Quick Category Chips
st.markdown("#### ⚡ Quick Search Presets")
QUICK_CHIPS = [
    ("☕ Best Cafes", "Best cafe with Wi-Fi"),
    ("🍽️ Top Restaurants", "Best restaurant for dinner"),
    ("💪 Fitness Gyms", "Best gym with parking and AC"),
    ("🏥 Hospitals", "Best hospital with emergency care"),
    ("💊 24x7 Pharmacies", "Pharmacy with home delivery"),
    ("👓 Opticals", "Best optical store for eyeglasses"),
    ("🧁 Bakeries", "Best bakery for cakes and pastries"),
    ("🏨 Hotels", "Best hotel stay"),
]
chip_cols = st.columns(4)
for idx, (chip_label, chip_query) in enumerate(QUICK_CHIPS):
    with chip_cols[idx % 4]:
        if st.button(chip_label, key=f"home_chip_{idx}", use_container_width=True):
            st.session_state["home_query_input"] = chip_query
            st.session_state["last_query"] = chip_query

# Search Studio Form
st.markdown("### 🔎 Search What You Require")
with st.container():
    search_query = st.text_input(
        "What are you looking for?",
        value=st.session_state.get("home_query_input", st.session_state.get("last_query", "")),
        placeholder='e.g., "Best cafe with Wi-Fi near Koramangala" or "Spectacle shop under ₹1500"',
        key="home_query_box",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dataset_cities = ["Auto-detect", "Bangalore", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata", "Jaipur"]
        sel_city = st.selectbox("📍 City", options=dataset_cities, index=1, key="home_city_sel")
    with c2:
        area_options = ["City Center"] + get_city_areas(sel_city) if sel_city != "Auto-detect" else ["Auto-detect"]
        sel_area = st.selectbox("🧭 Your Area (for Distance)", options=area_options, key="home_area_sel")
    with c3:
        dist_options = {"Any Distance": None, "Within 3 km": 3.0, "Within 5 km": 5.0, "Within 10 km": 10.0, "Within 20 km": 20.0}
        sel_dist_label = st.selectbox("📏 Max Distance", options=list(dist_options.keys()), key="home_dist_sel")
        max_dist_km = dist_options[sel_dist_label]
    with c4:
        sort_options = {
            "🏆 Best Overall (Distance + Rating + Reviews)": "best",
            "📏 Closest Distance First": "distance",
            "⭐ Highest Rating First": "rating",
            "💬 Best Reviews & Sentiment": "reviews",
        }
        sel_sort_label = st.selectbox("⚖️ Compare By", options=list(sort_options.keys()), key="home_sort_sel")
        sort_mode = sort_options[sel_sort_label]

    c5, c6, c7 = st.columns([2, 1, 1.4])
    with c5:
        sel_category = st.selectbox("🏷️ Category (Optional)", options=["Auto-detect"] + CATEGORIES, key="home_cat_sel")
    with c6:
        max_budget = st.number_input("💰 Max Budget (₹)", min_value=0, max_value=25000, value=0, step=100, key="home_budget_sel")
    with c7:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_search = st.button("🚀 Compare & Find Best", use_container_width=True, type="primary", key="home_run_btn")

if run_search:
    q_text = (search_query or "").strip()
    if not q_text and sel_category == "Auto-detect":
        st.warning("Please enter what you are looking for or pick a category.")
    else:
        effective_q = q_text if q_text else f"Best {sel_category} in {sel_city if sel_city != 'Auto-detect' else ''}".strip()
        with st.spinner("🤖 Comparing distance, star ratings, and customer reviews..."):
            res = natural_language_search(
                query=effective_q,
                top_n=8,
                user_id=user_id,
                category_override=None if sel_category == "Auto-detect" else sel_category,
                city_override=None if sel_city == "Auto-detect" else sel_city,
                area_override=None if sel_area in ("City Center", "Auto-detect") else sel_area,
                budget_override=max_budget if max_budget > 0 else None,
                max_distance_km=max_dist_km,
                sort_by=sort_mode,
            )
        st.session_state["home_results"] = res.get("results", [])
        st.session_state["home_search_meta"] = res
        st.session_state["last_query"] = effective_q
        st.session_state["search_results"] = res.get("results", [])
        st.session_state["last_executed_query"] = effective_q

# Display Results
home_results = st.session_state.get("home_results", [])
search_meta = st.session_state.get("home_search_meta", {})

if home_results:
    st.markdown("---")
    ref_loc = search_meta.get("reference_location", {})
    ref_area = ref_loc.get("area") or "City Center"
    ref_city = ref_loc.get("city") or "Selected Location"
    st.caption(f"📍 Distances measured from **{ref_area}, {ref_city}**")

    # 1. #1 Best Winner Card
    render_best_winner_card(home_results[0], total_compared=len(home_results))

    # 2. Distance vs Rating vs Review Comparison Table
    st.markdown("### 📊 Distance, Rating & Review Comparison")
    comp_rows = []
    for idx, b in enumerate(home_results, start=1):
        d_km = b.get("distance_km")
        comp_rows.append({
            "Rank": f"#{idx}" + (" 🏆" if idx == 1 else ""),
            "Business": b.get("name", ""),
            "Area": b.get("area", "") or b.get("city", ""),
            "Distance": f"{float(d_km):.2f} km" if d_km is not None else "—",
            "Rating": f"{float(b.get('rating', 0)):.1f} ⭐",
            "Reviews": f"{int(b.get('review_count', 0)):,}",
            "Positive Sentiment": f"{float(b.get('positive_percent', b.get('sentiment_score', 0))):.0f}%",
            "Price": b.get("price_range") or "—",
            "Best Score": f"{float(b.get('recommendation_score', 0)):.1f}%",
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # 3. Interactive Map + Ranked Cards
    tab_cards, tab_map = st.tabs(["🏅 Ranked Recommendations", "🗺️ Map View"])

    with tab_cards:
        for rank, b in enumerate(home_results, start=1):
            bid = b.get("id")
            name = html.escape(str(b.get("name", "Business")))
            cat = html.escape(str(b.get("category", "")))
            area = html.escape(str(b.get("area", "")))
            city = html.escape(str(b.get("city", "")))
            loc_str = f"{area}, {city}" if area and city else (city or area or "India")
            dist_val = b.get("distance_km")
            dist_txt = f"{float(dist_val):.2f} km away" if dist_val is not None else "City match"
            rating = float(b.get("rating", 0.0) or 0.0)
            rev_cnt = int(b.get("review_count", 0) or 0)
            pos_pct = float(b.get("positive_percent", b.get("sentiment_score", 0.0)) or 0.0)
            score = float(b.get("recommendation_score", 0.0) or 0.0)
            price = html.escape(str(b.get("price_range") or "Pricing varies"))
            rank_cls = "rank-badge top" if rank <= 3 else "rank-badge"
            ring_color = "#43E97B" if score >= 75 else ("#6C63FF" if score >= 55 else "#FFC107")

            col_card, col_side = st.columns([3.8, 1.1])
            with col_card:
                st.markdown(
                    f"""
                    <div class='business-card'>
                        <div style='display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;'>
                            <div style='display:flex; align-items:center; gap:10px; flex-wrap:wrap;'>
                                <span class='{rank_cls}'>#{rank}</span>
                                <span class='business-card-title' style='margin:0;'>{name}</span>
                                <span class='business-card-category'>{cat}</span>
                            </div>
                            <span style='color:#9AA3B2; font-size:0.84rem;'>📍 {loc_str}</span>
                        </div>
                        <div class='metric-pill-row'>
                            <span class='metric-pill dist'>📏 {dist_txt}</span>
                            <span class='metric-pill rating'>⭐ {rating:.1f} / 5.0</span>
                            <span class='metric-pill review'>💬 {rev_cnt:,} reviews ({pos_pct:.0f}% positive)</span>
                            <span class='metric-pill price'>💰 {price}</span>
                        </div>
                        <div style='margin-top:6px;'>{format_facilities_badges(b.get('facilities', ''))}</div>
                        <div style='color:#9AA3B2; font-size:0.84rem; margin-top:8px;'>
                            {html.escape(str(b.get('description', '')))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.expander(f"💬 Customer Reviews & AI Reason — {name}", expanded=False):
                    exp = b.get("explanation", {})
                    if exp.get("main_explanation"):
                        st.markdown(f"**AI Summary:** {exp['main_explanation']}")
                    revs = b.get("reviews_list", [])
                    if revs:
                        for r in revs:
                            st.markdown(
                                f"- **{html.escape(str(r.get('reviewer_name', 'User')))}** "
                                f"({float(r.get('rating', 0)):.0f}⭐): {html.escape(str(r.get('review_text', '')))}"
                            )
                    else:
                        st.caption("No detailed review snippets stored.")

            with col_side:
                st.markdown(
                    f"<div class='score-ring' style='--p:{min(score, 100):.0f}; --c:{ring_color};'>"
                    f"<span>{score:.0f}%</span></div>"
                    f"<div class='score-ring-label'>Best Match</div>",
                    unsafe_allow_html=True,
                )
                in_cmp = bid in st.session_state.compare_list
                if st.button("✅ In Compare" if in_cmp else "⚖️ Compare", key=f"home_cmp_{bid}_{rank}", use_container_width=True):
                    if in_cmp:
                        st.session_state.compare_list = [x for x in st.session_state.compare_list if x != bid]
                    elif len(st.session_state.compare_list) < 3:
                        st.session_state.compare_list.append(bid)
                    else:
                        st.warning("Compare list supports up to 3 places.")
                    st.rerun()

                fav_now = is_favourite(user_id, bid) if user_id else False
                if st.button("❤️ Saved" if fav_now else "🤍 Save", key=f"home_fav_{bid}_{rank}", use_container_width=True):
                    if fav_now:
                        remove_favourite(user_id, bid)
                    else:
                        add_favourite(user_id, bid)
                    st.rerun()

        if len(st.session_state.compare_list) >= 2:
            if st.button("⚖️ Open Side-by-Side Comparison Tool →", use_container_width=True, type="primary"):
                st.switch_page("pages/4_Compare_Businesses.py")

    with tab_map:
        display_map_in_streamlit(
            home_results,
            center_city=ref_loc.get("city"),
            height=460,
            user_lat=ref_loc.get("lat"),
            user_lon=ref_loc.get("lon"),
            user_label=f"Your Reference ({ref_area})",
        )

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align:center; color:#9AA3B2; font-size:0.8rem; padding:0.75rem;'>
        🔍 <b>LocalLens</b> v2.0 &nbsp;|&nbsp;
        Distance + Rating + Review Comparison Engine &nbsp;|&nbsp;
        <span style='color:#6C63FF;'>Built with Streamlit, NLTK &amp; Scikit-learn</span>
    </div>
    """,
    unsafe_allow_html=True,
)
