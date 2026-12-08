"""
pages/5_Favourites.py - Saved Businesses & Personal Preferences
===============================================================
Enables users to manage bookmarked businesses, configure personalized
recommendation preferences, and review past feedback interactions.
"""

import os
import sys
import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# Path & Environment Setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Module Imports
# ---------------------------------------------------------------------------
from modules.personalization import (
    get_favourites,
    remove_favourite,
    save_user_preferences,
    get_user_preferences,
    get_user_feedback_history,
)
from database.db import SessionLocal
from database import models
from config import CATEGORIES, INDIAN_CITIES, FACILITIES
from utils.helpers import display_rating_stars, format_facilities_badges, show_empty_state

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="❤️ Favourites | LocalLens",
    page_icon="❤️",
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

if "compare_list" not in st.session_state:
    st.session_state["compare_list"] = []

# ---------------------------------------------------------------------------
# Page Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class='hero-banner' style='padding: 2rem 1.5rem; margin-bottom: 1.5rem;'>
    <div style='font-size: 2.5rem; margin-bottom: 0.3rem;'>❤️ My Favourites & Preferences</div>
    <div class='hero-subtitle'>
        Access your saved establishments, fine-tune your personalized recommendation filters, and review feedback.
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Authentication Check
# ---------------------------------------------------------------------------
is_authenticated = st.session_state.get("logged_in") and st.session_state.get("user")

if not is_authenticated:
    st.info("ℹ️ Please log in to view and manage your saved favourites, custom preferences, and feedback history.")
    
    col_login, _ = st.columns([1, 1])
    with col_login:
        with st.form("favourites_quick_login"):
            st.markdown("### 🔑 Quick Login")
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

    st.stop()

# User is authenticated
current_user = st.session_state.get("user", {})
user_id = current_user.get("id")
username = current_user.get("username", "User")

# ---------------------------------------------------------------------------
# Main Tabs: Favourites, Preferences, Feedback History
# ---------------------------------------------------------------------------
tab_favs, tab_prefs, tab_feedback = st.tabs([
    "❤️ Saved Businesses",
    "⚙️ My Preferences",
    "💬 Feedback & Interactions",
])

# ===========================================================================
# TAB 1: SAVED BUSINESSES
# ===========================================================================
with tab_favs:
    try:
        with SessionLocal() as session:
            fav_businesses = get_favourites(
                user_id=user_id,
                session=session,
                FavouriteModel=models.Favourite,
                BusinessModel=models.Business,
            )
    except Exception as e:
        st.error(f"Error fetching favourites: {e}")
        fav_businesses = []

    st.markdown(f"### 🔖 Saved Places ({len(fav_businesses)})")

    if not fav_businesses:
        show_empty_state(
            message="You haven't saved any businesses to your favourites yet. Click ❤️ on any recommendation card to bookmark it here!",
            icon="❤️",
        )
    else:
        st.caption(f"Showing all {len(fav_businesses)} businesses bookmarked by **{username}**")

        for b in fav_businesses:
            bid = b.get("id")
            name = b.get("name", "Unnamed Establishment")
            cat = b.get("category", "General")
            city = b.get("city", "")
            area = b.get("area", "")
            rating = b.get("rating", 0.0)
            reviews = b.get("review_count", 0)
            price = b.get("price_range") or (
                f"₹{b.get('price_min')} - ₹{b.get('price_max')}"
                if b.get("price_min") and b.get("price_max")
                else "Pricing varies"
            )
            saved_date = b.get("saved_at", "Recently")
            facilities = b.get("facilities", "")
            lat = b.get("latitude")
            lon = b.get("longitude")

            # Outer container
            with st.container():
                st.markdown(f"""
                <div class='business-card' style='margin-bottom: 0.5rem;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <span class='business-card-category'>{cat}</span>
                        <span style='font-size: 0.75rem; color: #9AA3B2;'>Saved on {saved_date}</span>
                    </div>
                    <div class='business-card-title' style='margin-top: 0.4rem;'>{name}</div>
                    <div class='business-card-location'>
                        📍 {area}{', ' if area else ''}{city} &nbsp;·&nbsp; 
                        <span style='color: #43E97B; font-weight: 700;'>{rating:.1f} ⭐</span> ({reviews} reviews) &nbsp;·&nbsp;
                        <span style='color: #B4B8FF;'>💰 {price}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                if facilities:
                    st.markdown(f"<div style='margin-left: 0.5rem; margin-bottom: 0.5rem;'>{format_facilities_badges(facilities)}</div>", unsafe_allow_html=True)

                # Action row
                act_col1, act_col2, act_col3, _ = st.columns([1.5, 1.8, 1.8, 4])

                with act_col1:
                    if st.button("❌ Remove", key=f"fav_rem_{bid}", use_container_width=True):
                        with SessionLocal() as session:
                            remove_favourite(user_id, bid, session=session, FavouriteModel=models.Favourite)
                        st.toast(f"Removed '{name}' from favourites.")
                        st.rerun()

                with act_col2:
                    is_in_compare = bid in st.session_state.get("compare_list", [])
                    if is_in_compare:
                        st.button("⚖️ In Compare", key=f"fav_cmp_dis_{bid}", disabled=True, use_container_width=True)
                    else:
                        if st.button("⚖️ Add to Compare", key=f"fav_cmp_{bid}", use_container_width=True):
                            if len(st.session_state["compare_list"]) >= 3:
                                st.warning("Compare list holds up to 3 businesses. Please clear existing ones first.")
                            else:
                                st.session_state["compare_list"].append(bid)
                                st.toast(f"Added '{name}' to Compare list!")
                                st.rerun()

                with act_col3:
                    map_expanded = st.toggle("🗺️ Show Map", key=f"fav_map_tog_{bid}")

                if map_expanded:
                    if lat and lon:
                        map_df = pd.DataFrame([{"lat": float(lat), "lon": float(lon)}])
                        st.map(map_df, zoom=14)
                        st.caption(f"Coordinates: {lat:.4f}° N, {lon:.4f}° E")
                    else:
                        st.info(f"Geographic coordinates not recorded for {name}.")

                st.markdown("<hr style='margin: 10px 0 16px 0; border: none; border-top: 1px solid rgba(108,99,255,0.15);'>", unsafe_allow_html=True)


# ===========================================================================
# TAB 2: USER PREFERENCES
# ===========================================================================
with tab_prefs:
    st.markdown("### ⚙️ Personalized Recommendation Preferences")
    st.markdown(
        "Configure your preferred categories, favourite cities, budget thresholds, and desired amenities. "
        "Our AI recommendation engine uses these weights to prioritize results for you."
    )

    # Fetch stored preferences
    with SessionLocal() as session:
        stored_prefs = get_user_preferences(
            user_id=user_id,
            session=session,
            UserPreferenceModel=models.UserPreference,
        )

    # Clean existing preferences to match valid options
    valid_stored_cats = [c for c in stored_prefs.get("categories", []) if c in CATEGORIES]
    valid_stored_cities = [c for c in stored_prefs.get("cities", []) if c in INDIAN_CITIES]
    valid_stored_facs = [f for f in stored_prefs.get("facilities", []) if f in FACILITIES]
    curr_b_min = int(stored_prefs.get("budget_min", 0) or 0)
    curr_b_max = int(stored_prefs.get("budget_max", 2000) or 2000)

    with st.form("user_preferences_form"):
        st.markdown("#### 1. Business Categories")
        pref_cats = st.multiselect(
            "Select your favorite establishment types",
            options=CATEGORIES,
            default=valid_stored_cats,
            placeholder="e.g. Restaurants, Cafes, Gyms...",
        )

        st.markdown("#### 2. Preferred Cities")
        pref_cities = st.multiselect(
            "Select cities you frequently explore",
            options=INDIAN_CITIES,
            default=valid_stored_cities,
            placeholder="e.g. Bengaluru, Mumbai, Delhi...",
        )

        st.markdown("#### 3. Budget Limits (₹)")
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            pref_b_min = st.number_input(
                "Minimum Budget per visit (₹)",
                min_value=0,
                max_value=100000,
                value=curr_b_min,
                step=50,
            )
        with b_col2:
            pref_b_max = st.number_input(
                "Maximum Budget per visit (₹)",
                min_value=50,
                max_value=100000,
                value=curr_b_max,
                step=100,
            )

        st.markdown("#### 4. Mandatory / Preferred Amenities")
        pref_facs = st.multiselect(
            "Select essential amenities you always look for",
            options=FACILITIES,
            default=valid_stored_facs,
            placeholder="e.g. Wi-Fi, AC, Parking, Outdoor Seating...",
        )

        st.markdown("<br>", unsafe_allow_html=True)
        save_pref_submit = st.form_submit_button("💾 Save Preferences", use_container_width=True, type="primary")

    if save_pref_submit:
        if pref_b_min >= pref_b_max:
            st.error("❌ Minimum budget must be strictly less than maximum budget.")
        else:
            new_prefs = {
                "categories": pref_cats,
                "cities": pref_cities,
                "budget_min": pref_b_min,
                "budget_max": pref_b_max,
                "facilities": pref_facs,
            }
            with SessionLocal() as session:
                save_res = save_user_preferences(
                    user_id=user_id,
                    preferences=new_prefs,
                    session=session,
                    UserPreferenceModel=models.UserPreference,
                )
            if save_res.get("success"):
                st.success("✅ Preferences saved successfully! Your recommendations will now incorporate these settings.")
            else:
                st.error(f"❌ Failed to save preferences: {save_res.get('message')}")


# ===========================================================================
# TAB 3: FEEDBACK & INTERACTION HISTORY
# ===========================================================================
with tab_feedback:
    st.markdown("### 📝 My Feedback & Interaction History")
    st.caption("A chronological record of businesses you have liked, disliked, visited, or reviewed.")

    with SessionLocal() as session:
        feedback_history = get_user_feedback_history(
            user_id=user_id,
            session=session,
            UserFeedbackModel=models.UserFeedback,
            BusinessModel=models.Business,
        )

    if not feedback_history:
        show_empty_state(
            message="No feedback interactions recorded yet. When you visit places or click feedback thumbs on recommendations, they will appear here.",
            icon="💬",
        )
    else:
        st.markdown(f"**Total interactions recorded:** {len(feedback_history)}")
        
        # Display as a styled table or cards
        fb_records = []
        for fb in feedback_history:
            fb_type = fb.get("feedback_type", "").lower()
            badge_icon = "👍 Liked" if fb_type == "like" else ("👎 Disliked" if fb_type == "dislike" else "📍 Visited")
            fb_records.append({
                "Business": fb.get("business_name"),
                "Category": fb.get("category"),
                "City": fb.get("city"),
                "Action": badge_icon,
                "Rating Given": f"{fb.get('rating')} ⭐" if fb.get("rating") else "—",
                "Comment": fb.get("comment") or "—",
                "Date": fb.get("date"),
            })

        fb_df = pd.DataFrame(fb_records)
        st.dataframe(fb_df, use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9AA3B2; font-size:0.8rem;'>
    ❤️ <b>LocalLens Favourites & Personalization Engine</b> &nbsp;|&nbsp;
    Logged in as <b>{0}</b>
</div>
""".format(username), unsafe_allow_html=True)
