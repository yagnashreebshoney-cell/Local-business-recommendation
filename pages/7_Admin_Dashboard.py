"""
pages/7_Admin_Dashboard.py - Comprehensive Administrative Management Portal
============================================================================
Provides admin privileges for system telemetry, full business CRUD, batch CSV
import/export, user registry auditing, review moderation, and NLP sentiment updates.
"""

import os
import sys
import tempfile
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
from modules.authentication import require_admin, is_admin, get_all_users, log_admin_action, login_user
from modules.business_manager import (
    get_all_businesses,
    add_business,
    update_business,
    delete_business,
    import_from_csv,
    get_business_reviews,
    add_review,
    delete_review,
    get_business_statistics,
    export_to_csv,
)
from modules.sentiment_analysis import analyze_single_review, batch_analyze_and_update
from database.db import SessionLocal
from database import models
from config import CATEGORIES, INDIAN_CITIES, PRICE_RANGES, FACILITIES
from utils.helpers import show_empty_state

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🛡️ Admin Dashboard | LocalLens",
    page_icon="🛡️",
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

if "editing_business_id" not in st.session_state:
    st.session_state["editing_business_id"] = None

if "deleting_business_id" not in st.session_state:
    st.session_state["deleting_business_id"] = None

# ---------------------------------------------------------------------------
# Authentication & Role Verification
# ---------------------------------------------------------------------------
current_user = st.session_state.get("user")
user_is_admin = is_admin(current_user)

if not user_is_admin:
    st.markdown("""
    <div class='hero-banner' style='padding: 2rem 1.5rem; margin-bottom: 1.5rem;'>
        <div style='font-size: 2.5rem; margin-bottom: 0.3rem;'>🛡️ Administrator Portal</div>
        <div class='hero-subtitle'>Access restricted to verified administrative operators.</div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.get("logged_in"):
        st.warning("🔒 Administrative credentials required. Please authenticate below:")
        col_admin_login, _ = st.columns([1, 1])
        with col_admin_login:
            with st.form("admin_auth_form"):
                st.markdown("### 🔑 Admin Sign In")
                admin_user = st.text_input("Admin Username", placeholder="e.g. admin")
                admin_pass = st.text_input("Password", type="password")
                admin_submit = st.form_submit_button("Authenticate as Admin", use_container_width=True, type="primary")

            if admin_submit:
                if admin_user and admin_pass:
                    res = login_user(admin_user, admin_pass)
                    if res.get("success"):
                        user_obj = res.get("user")
                        if user_obj.get("role") == "admin":
                            st.session_state["logged_in"] = True
                            st.session_state["user"] = user_obj
                            st.session_state["role"] = "admin"
                            st.success("Admin authorization confirmed!")
                            st.rerun()
                        else:
                            st.error("⛔ Access Denied: This account does not possess administrator privileges.")
                    else:
                        st.error(f"❌ {res.get('message', 'Authentication failed.')}")
                else:
                    st.warning("Please enter both username and password.")
    else:
        st.error("⛔ Access Denied: You are logged in as a standard user. Admin privileges are required to access this portal.")
        if st.button("Log out"):
            st.session_state["logged_in"] = False
            st.session_state["user"] = None
            st.session_state["role"] = None
            st.rerun()

    st.stop()

# Admin is confirmed
admin_id = current_user.get("id")
admin_username = current_user.get("username", "Admin")

# ---------------------------------------------------------------------------
# Page Header (Admin Confirmed)
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class='hero-banner' style='padding: 2rem 1.5rem; margin-bottom: 1.5rem;'>
    <div style='display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;'>
        <div>
            <div style='font-size: 2.4rem; font-weight: 800; margin-bottom: 0.3rem;'>🛡️ LocalLens Admin Dashboard</div>
            <div class='hero-subtitle'>Enterprise directory oversight, live data governance, and NLP operations.</div>
        </div>
        <div style='background: rgba(108, 99, 255, 0.25); border: 1px solid #6C63FF; padding: 6px 16px; border-radius: 9999px; font-weight: 600; color: #B4B8FF; font-size: 0.85rem;'>
            👤 Verified Admin: {admin_username}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Admin Tabs Navigation
# ---------------------------------------------------------------------------
tab_overview, tab_manage, tab_add, tab_import, tab_reviews = st.tabs([
    "📊 Overview & Telemetry",
    "🏢 Manage Businesses",
    "➕ Add New Business",
    "📤 CSV Batch Operations",
    "💬 Review Moderation",
])

# ===========================================================================
# TAB 1: OVERVIEW & TELEMETRY
# ===========================================================================
with tab_overview:
    st.markdown("### 📈 System Telemetry & Aggregates")

    # Fetch system metrics
    stats = get_business_statistics()
    
    with SessionLocal() as session:
        total_users = session.query(models.User).count()
        total_searches = session.query(models.SearchHistory).count()
        recent_users = (
            session.query(models.User)
            .order_by(models.User.created_at.desc())
            .limit(10)
            .all()
        )
        recent_logs = (
            session.query(models.AdminLog, models.User.username)
            .outerjoin(models.User, models.AdminLog.admin_id == models.User.id)
            .order_by(models.AdminLog.created_at.desc())
            .limit(20)
            .all()
        )

    # Metric Cards Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class='stat-card' style='border-color: rgba(108, 99, 255, 0.5);'>
            <div class='stat-number'>{stats.get('total_businesses', 0)}</div>
            <div class='stat-label'>Total Establishments</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class='stat-card' style='border-color: rgba(67, 233, 123, 0.5);'>
            <div class='stat-number' style='color: #43E97B;'>{total_users}</div>
            <div class='stat-label'>Registered Users</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class='stat-card' style='border-color: rgba(255, 101, 132, 0.5);'>
            <div class='stat-number' style='color: #FF6584;'>{stats.get('total_reviews', 0)}</div>
            <div class='stat-label'>Total Reviews</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class='stat-card' style='border-color: rgba(245, 158, 11, 0.5);'>
            <div class='stat-number' style='color: #F59E0B;'>{total_searches}</div>
            <div class='stat-label'>Search Inquiries</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Category and City Distribution Visualizations
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Establishments by Category")
        cat_counts = stats.get("categories_count", {})
        if cat_counts:
            sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            cat_df = pd.DataFrame(sorted_cats, columns=["Category", "Count"])
            fig_cat = px.bar(
                cat_df,
                x="Count",
                y="Category",
                orientation="h",
                color_discrete_sequence=["#6C63FF"],
            )
            fig_cat.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED"),
                xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                yaxis=dict(gridcolor="rgba(108,99,255,0.1)", categoryorder="total ascending"),
                margin=dict(l=10, r=10, t=10, b=30),
                height=300,
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        else:
            st.caption("No category distribution data available.")

    with chart_col2:
        st.markdown("#### Establishments by City")
        city_counts = stats.get("cities_count", {})
        if city_counts:
            sorted_cities = sorted(city_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            city_df = pd.DataFrame(sorted_cities, columns=["City", "Count"])
            fig_city = px.bar(
                city_df,
                x="Count",
                y="City",
                orientation="h",
                color_discrete_sequence=["#43E97B"],
            )
            fig_city.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E8EAED"),
                xaxis=dict(gridcolor="rgba(108,99,255,0.1)"),
                yaxis=dict(gridcolor="rgba(108,99,255,0.1)", categoryorder="total ascending"),
                margin=dict(l=10, r=10, t=10, b=30),
                height=300,
            )
            st.plotly_chart(fig_city, use_container_width=True)
        else:
            st.caption("No city distribution data available.")

    st.markdown("---")

    # Tables: Recent Registrations & Admin Action Log
    row_t1, row_t2 = st.columns(2)

    with row_t1:
        st.markdown("#### 👥 Recent User Registrations")
        if recent_users:
            u_data = [
                {
                    "ID": u.id,
                    "Username": u.username,
                    "Email": u.email,
                    "Role": u.role,
                    "Active": "✅" if u.is_active else "❌",
                    "Joined": u.created_at.strftime("%Y-%m-%d") if u.created_at else "N/A",
                }
                for u in recent_users
            ]
            st.dataframe(pd.DataFrame(u_data), use_container_width=True)
        else:
            st.caption("No users found.")

    with row_t2:
        st.markdown("#### 📜 Recent Administrative Action Logs")
        if recent_logs:
            l_data = [
                {
                    "Time": log.created_at.strftime("%H:%M %d-%b") if log.created_at else "N/A",
                    "Admin": uname or f"ID:{log.admin_id}",
                    "Action": log.action,
                    "Details": log.details[:40] + ("..." if len(log.details or "") > 40 else ""),
                }
                for log, uname in recent_logs
            ]
            st.dataframe(pd.DataFrame(l_data), use_container_width=True)
        else:
            st.caption("No administrative action logs recorded yet.")


# ===========================================================================
# TAB 2: MANAGE BUSINESSES
# ===========================================================================
with tab_manage:
    st.markdown("### 🏢 Business Directory Management")

    # If currently in edit mode, show the Edit Form at the top
    edit_id = st.session_state.get("editing_business_id")
    if edit_id:
        st.markdown("---")
        with SessionLocal() as session:
            edit_biz = session.query(models.Business).filter(models.Business.id == edit_id).first()

        if edit_biz:
            st.markdown(f"### ✏️ Editing Establishment: **{edit_biz.name}** (ID: {edit_id})")
            
            with st.form("edit_business_form"):
                e_col1, e_col2 = st.columns(2)
                with e_col1:
                    e_name = st.text_input("Business Name *", value=edit_biz.name)
                    e_cat = st.selectbox(
                        "Category *",
                        options=CATEGORIES,
                        index=CATEGORIES.index(edit_biz.category) if edit_biz.category in CATEGORIES else 0,
                    )
                    e_city = st.selectbox(
                        "City *",
                        options=INDIAN_CITIES,
                        index=INDIAN_CITIES.index(edit_biz.city) if edit_biz.city in INDIAN_CITIES else 0,
                    )
                    e_area = st.text_input("Area / Locality", value=edit_biz.area or "")
                    e_addr = st.text_input("Full Address", value=edit_biz.address or "")
                    e_hours = st.text_input("Opening Hours", value=edit_biz.opening_hours or "")

                with e_col2:
                    e_price_range = st.selectbox(
                        "Price Range Label",
                        options=[""] + PRICE_RANGES,
                        index=PRICE_RANGES.index(edit_biz.price_range) + 1 if edit_biz.price_range in PRICE_RANGES else 0,
                    )
                    p_c1, p_c2 = st.columns(2)
                    with p_c1:
                        e_pmin = st.number_input("Min Price (₹)", value=int(edit_biz.price_min or 0), step=50)
                    with p_c2:
                        e_pmax = st.number_input("Max Price (₹)", value=int(edit_biz.price_max or 1000), step=100)

                    e_rating = st.slider("Rating", min_value=0.0, max_value=5.0, value=float(edit_biz.rating or 4.0), step=0.1)
                    e_reviews = st.number_input("Review Count", value=int(edit_biz.review_count or 0), step=1)

                    lat_c, lon_c = st.columns(2)
                    with lat_c:
                        e_lat = st.number_input("Latitude", value=float(edit_biz.latitude or 12.9716), format="%.4f")
                    with lon_c:
                        e_lon = st.number_input("Longitude", value=float(edit_biz.longitude or 77.5946), format="%.4f")

                existing_facs = [f.strip() for f in (edit_biz.facilities or "").split(",") if f.strip() and f.strip() in FACILITIES]
                e_facilities = st.multiselect("Facilities / Amenities", options=FACILITIES, default=existing_facs)
                e_services = st.text_input("Services (comma-separated)", value=edit_biz.services or "")
                e_desc = st.text_area("Description", value=edit_biz.description or "")

                btn_e_sub, btn_e_can = st.columns([1, 1])
                with btn_e_sub:
                    save_edit = st.form_submit_button("💾 Update Business", use_container_width=True, type="primary")
                with btn_e_can:
                    cancel_edit = st.form_submit_button("Cancel", use_container_width=True)

            if cancel_edit:
                st.session_state["editing_business_id"] = None
                st.rerun()

            if save_edit:
                update_data = {
                    "name": e_name,
                    "category": e_cat,
                    "city": e_city,
                    "area": e_area,
                    "address": e_addr,
                    "opening_hours": e_hours,
                    "price_range": e_price_range if e_price_range else None,
                    "price_min": e_pmin,
                    "price_max": e_pmax,
                    "rating": e_rating,
                    "review_count": e_reviews,
                    "latitude": e_lat,
                    "longitude": e_lon,
                    "facilities": ", ".join(e_facilities),
                    "services": e_services,
                    "description": e_desc,
                }
                res = update_business(edit_id, update_data, admin_id=admin_id)
                if res.get("success"):
                    st.success(f"✅ Business '{e_name}' successfully updated!")
                    st.session_state["editing_business_id"] = None
                    st.rerun()
                else:
                    st.error(f"❌ Update error: {res.get('message')}")
        st.markdown("---")

    # Search & Filter Controls
    f_c1, f_c2, f_c3 = st.columns([2, 1, 1])
    with f_c1:
        search_txt = st.text_input("🔍 Search Businesses by Name or Area", placeholder="e.g. Chai, Fitness, Indiranagar...")
    with f_c2:
        filter_cat = st.selectbox("Category Filter", options=["All Categories"] + CATEGORIES)
    with f_c3:
        filter_city = st.selectbox("City Filter", options=["All Cities"] + INDIAN_CITIES)

    # Query matching businesses
    q_cat = None if filter_cat == "All Categories" else filter_cat
    q_city = None if filter_city == "All Cities" else filter_city
    q_search = search_txt.strip() if search_txt.strip() else None

    biz_list = get_all_businesses(category=q_cat, city=q_city, search_term=q_search, limit=50)

    # Export Button & Summary Row
    e_col, s_col = st.columns([1, 4])
    with e_col:
        # Export all active businesses as CSV
        exp_success, exp_path, exp_df = export_to_csv()
        if exp_success and exp_df is not None:
            csv_bytes = exp_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Export All to CSV",
                data=csv_bytes,
                file_name=f"locallens_businesses_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    with s_col:
        st.markdown(f"Found **{len(biz_list)} establishments** matching criteria (showing up to 50):")

    if not biz_list:
        show_empty_state("No businesses match your search filters.", icon="🏢")
    else:
        for b in biz_list:
            bid = b["id"]
            with st.container():
                st.markdown(f"""
                <div class='business-card' style='padding: 0.8rem 1.2rem; margin-bottom: 0.4rem;'>
                    <div style='display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap;'>
                        <div>
                            <span style='font-size: 1.15rem; font-weight: 700; color: #FFFFFF;'>{b['name']}</span>
                            <span class='business-card-category' style='margin-left: 0.6rem;'>{b['category']}</span>
                        </div>
                        <div style='font-size: 0.85rem; color: #43E97B; font-weight: 700;'>
                            {b.get('rating', 0.0):.1f} ⭐ ({b.get('review_count', 0)} reviews)
                        </div>
                    </div>
                    <div style='margin-top: 0.3rem; font-size: 0.85rem; color: #9AA3B2;'>
                        📍 {b.get('area', '')}{', ' if b.get('area') else ''}{b.get('city', '')} &nbsp;|&nbsp; 
                        💰 {b.get('price_range', 'Pricing varies')} &nbsp;|&nbsp; 
                        🏪 {b.get('facilities', 'None listed')[:40]}...
                    </div>
                </div>
                """, unsafe_allow_html=True)

                act1, act2, act3 = st.columns([1.2, 1.2, 5])
                with act1:
                    if st.button("✏️ Edit", key=f"btn_edit_{bid}", use_container_width=True):
                        st.session_state["editing_business_id"] = bid
                        st.rerun()

                with act2:
                    is_confirming = st.session_state.get("deleting_business_id") == bid
                    if is_confirming:
                        if st.button("⚠️ Confirm Delete", key=f"btn_conf_del_{bid}", type="primary", use_container_width=True):
                            del_res = delete_business(bid, hard_delete=False, admin_id=admin_id)
                            st.session_state["deleting_business_id"] = None
                            if del_res.get("success"):
                                st.toast(f"Deleted '{b['name']}'.")
                                st.rerun()
                            else:
                                st.error(del_res.get("message"))
                    else:
                        if st.button("🗑️ Delete", key=f"btn_del_{bid}", use_container_width=True):
                            st.session_state["deleting_business_id"] = bid
                            st.rerun()

                with act3:
                    if is_confirming:
                        if st.button("Cancel", key=f"btn_cancel_del_{bid}"):
                            st.session_state["deleting_business_id"] = None
                            st.rerun()

                st.markdown("<hr style='margin: 6px 0 12px 0; border: none; border-top: 1px solid rgba(108,99,255,0.12);'>", unsafe_allow_html=True)


# ===========================================================================
# TAB 3: ADD BUSINESS
# ===========================================================================
with tab_add:
    st.markdown("### ➕ Add New Business to Directory")
    st.caption("Provide comprehensive business attributes for cataloging and recommendation matching:")

    with st.form("add_business_form", clear_on_submit=False):
        a_col1, a_col2 = st.columns(2)

        with a_col1:
            a_name = st.text_input("Business Name *", placeholder="e.g. Blue Tokai Coffee Roasters")
            a_cat = st.selectbox("Category *", options=CATEGORIES, index=0)
            a_city = st.selectbox("City *", options=INDIAN_CITIES, index=0)
            a_area = st.text_input("Area / Neighbourhood", placeholder="e.g. Koramangala 4th Block")
            a_addr = st.text_input("Street Address", placeholder="e.g. 80 Feet Road, 4th Block")
            a_hours = st.text_input("Opening Hours", placeholder="e.g. 8:00 AM - 11:00 PM")

        with a_col2:
            a_price_range = st.selectbox("Price Tier Label", options=PRICE_RANGES, index=1)
            p_r1, p_r2 = st.columns(2)
            with p_r1:
                a_pmin = st.number_input("Min Price (₹)", min_value=0, max_value=100000, value=200, step=50)
            with p_r2:
                a_pmax = st.number_input("Max Price (₹)", min_value=0, max_value=100000, value=600, step=100)

            a_rating = st.slider("Initial Star Rating", min_value=0.0, max_value=5.0, value=4.2, step=0.1)
            a_reviews = st.number_input("Starting Review Count", min_value=0, max_value=100000, value=12, step=1)

            lat_col, lon_col = st.columns(2)
            with lat_col:
                a_lat = st.number_input("Latitude", value=12.9352, format="%.4f")
            with lon_col:
                a_lon = st.number_input("Longitude", value=77.6245, format="%.4f")

        a_facilities = st.multiselect("Available Facilities & Amenities", options=FACILITIES, default=["Wi-Fi", "AC"])
        a_services = st.text_input("Services / Offerings (comma-separated)", placeholder="e.g. Dine-in, Takeaway, Specialty Espresso")
        a_desc = st.text_area("Detailed Business Description", placeholder="e.g. Artisan coffee roastery offering single-origin brews, fresh bakery items, and quiet workstations.")

        st.markdown("<br>", unsafe_allow_html=True)
        add_submit = st.form_submit_button("🚀 Create Business Record", use_container_width=True, type="primary")

    if add_submit:
        new_biz_payload = {
            "name": a_name,
            "category": a_cat,
            "city": a_city,
            "area": a_area,
            "address": a_addr,
            "opening_hours": a_hours,
            "price_range": a_price_range,
            "price_min": a_pmin,
            "price_max": a_pmax,
            "rating": a_rating,
            "review_count": a_reviews,
            "latitude": a_lat,
            "longitude": a_lon,
            "facilities": ", ".join(a_facilities),
            "services": a_services,
            "description": a_desc,
        }

        with st.spinner("Validating and registering establishment..."):
            add_res = add_business(new_biz_payload, admin_id=admin_id)

        if add_res.get("success"):
            st.success(f"✅ Business '{a_name}' successfully created with ID: **{add_res.get('business_id')}**!")
            log_admin_action(admin_id, "add_business", f"Added business '{a_name}' (ID: {add_res.get('business_id')})")
        else:
            errors = add_res.get("errors", [])
            err_msg = add_res.get("message", "Validation failed.")
            st.error(f"❌ Failed to add business: {err_msg}")
            if errors:
                for err in errors:
                    st.error(f"• {err}")


# ===========================================================================
# TAB 4: CSV BATCH OPERATIONS
# ===========================================================================
with tab_import:
    st.markdown("### 📤 Batch CSV Import & Verification")
    st.markdown(
        "Upload a structured CSV file to import multiple establishments in bulk. "
        "Required columns: `name`, `category`, `city`. Optional columns include: `area`, `address`, `latitude`, `longitude`, `rating`, `price_range`, `facilities`, etc."
    )

    # Template Download
    template_cols = [
        "name", "category", "city", "area", "address",
        "latitude", "longitude", "rating", "review_count",
        "price_range", "price_min", "price_max",
        "facilities", "services", "opening_hours", "description"
    ]
    sample_df = pd.DataFrame([
        {
            "name": "Sample Artisan Cafe",
            "category": "Cafes",
            "city": "Bengaluru",
            "area": "Indiranagar",
            "address": "100ft Road, Indiranagar",
            "latitude": 12.9784,
            "longitude": 77.6408,
            "rating": 4.5,
            "review_count": 48,
            "price_range": "Affordable (₹200-₹500)",
            "price_min": 250,
            "price_max": 500,
            "facilities": "Wi-Fi, AC, Outdoor Seating",
            "services": "Cold Brew, Croissants, Breakfast",
            "opening_hours": "08:00 - 22:00",
            "description": "Premium specialty roastery and bakery."
        }
    ])
    csv_template_bytes = sample_df.to_csv(index=False).encode("utf-8")
    
    st.download_button(
        label="📄 Download CSV Import Template",
        data=csv_template_bytes,
        file_name="locallens_business_import_template.csv",
        mime="text/csv",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # File Uploader
    uploaded_file = st.file_uploader("Select CSV dataset to import", type=["csv"])

    if uploaded_file is not None:
        try:
            preview_df = pd.read_csv(uploaded_file)
            uploaded_file.seek(0)
            
            st.markdown(f"**Dataset Preview:** ({len(preview_df)} rows detected)")
            st.dataframe(preview_df.head(5), use_container_width=True)

            # Validate Required Columns
            req_cols = {"name", "category", "city"}
            actual_cols = {col.strip().lower() for col in preview_df.columns}
            missing_cols = req_cols - actual_cols

            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}. Cannot proceed with import.")
            else:
                st.success("✅ CSV column validation passed! Ready to import.")

                if st.button("🚀 Execute Batch Import", type="primary", use_container_width=True):
                    with st.spinner("Processing batch records and updating directory..."):
                        # Save file to temporary path
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                            tmp.write(uploaded_file.getbuffer())
                            tmp_path = tmp.name

                        try:
                            import_result = import_from_csv(tmp_path, admin_id=admin_id)
                        finally:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)

                    if import_result.get("success"):
                        st.success(
                            f"🎉 Import Completed! Successfully imported: **{import_result.get('imported', 0)}**, "
                            f"Skipped / Existing: **{import_result.get('skipped', 0)}**"
                        )
                        log_admin_action(
                            admin_id,
                            "csv_import",
                            f"Imported {import_result.get('imported')} records, skipped {import_result.get('skipped')}"
                        )
                    else:
                        st.error(f"❌ Import aborted: {import_result.get('errors')}")

        except Exception as e:
            st.error(f"Error parsing CSV file: {e}")


# ===========================================================================
# TAB 5: REVIEW MODERATION & SENTIMENT ENGINE
# ===========================================================================
with tab_reviews:
    st.markdown("### 💬 Review Moderation & Sentiment Re-Analysis")
    st.caption("Inspect user reviews, moderate flagged content, add feedback, and re-compute NLP sentiment scores across all records.")

    # Business Selection for Reviews
    all_biz = get_all_businesses(limit=200)
    biz_names = {f"{b['name']} ({b['city']})": b["id"] for b in all_biz}

    if not biz_names:
        st.warning("No businesses available.")
    else:
        sel_label = st.selectbox("Select Business to Inspect Reviews", options=list(biz_names.keys()))
        selected_bid = biz_names[sel_label]

        # Fetch reviews for selected business
        reviews = get_business_reviews(selected_bid)

        r_hdr1, r_hdr2 = st.columns([3, 1])
        with r_hdr1:
            st.markdown(f"#### Customer Reviews for **{sel_label}** ({len(reviews)} reviews)")
        with r_hdr2:
            add_rev_toggle = st.toggle("➕ Add Review", key="tog_add_rev")

        # Add Review Form
        if add_rev_toggle:
            with st.form("admin_add_review_form"):
                st.markdown("##### Post New Customer Review")
                ar_col1, ar_col2 = st.columns(2)
                with ar_col1:
                    r_reviewer = st.text_input("Reviewer Name", value=admin_username)
                with ar_col2:
                    r_rating = st.slider("Star Rating", min_value=1.0, max_value=5.0, value=5.0, step=0.5)
                r_text = st.text_area("Review Text", placeholder="Write natural language review...")

                sub_rev = st.form_submit_button("Post Review", type="primary")

                if sub_rev:
                    if r_text.strip():
                        rev_payload = {
                            "reviewer_name": r_reviewer.strip() or "Anonymous",
                            "rating": r_rating,
                            "review_text": r_text.strip(),
                        }
                        rev_res = add_review(selected_bid, rev_payload, user_id=admin_id)
                        if rev_res.get("success"):
                            st.success("✅ Review added and sentiment analyzed!")
                            log_admin_action(admin_id, "add_review", f"Added review to business ID {selected_bid}")
                            st.rerun()
                        else:
                            st.error("Failed to add review.")
                    else:
                        st.warning("Review text cannot be empty.")

        # Show Reviews List
        if not reviews:
            show_empty_state("No customer reviews recorded for this business yet.", icon="💬")
        else:
            for rev in reviews:
                rid = rev.get("id")
                sent_label = rev.get("sentiment_label", "neutral")
                badge_color = "#43E97B" if sent_label == "positive" else ("#FF6584" if sent_label == "negative" else "#F59E0B")
                
                with st.container():
                    st.markdown(f"""
                    <div class='business-card' style='padding: 0.8rem 1.2rem; margin-bottom: 0.4rem;'>
                        <div style='display: flex; justify-content: space-between; align-items: center;'>
                            <div>
                                <span style='font-weight: 700; color: #FFFFFF;'>{rev.get('reviewer_name', 'Anonymous')}</span>
                                <span style='color: #43E97B; margin-left: 0.5rem;'>{rev.get('rating', 0.0):.1f} ⭐</span>
                            </div>
                            <span style='background: rgba({ '67, 233, 123' if sent_label == 'positive' else ('255, 101, 132' if sent_label == 'negative' else '245, 158, 11') }, 0.2);
                                         color: {badge_color}; border: 1px solid {badge_color}; border-radius: 9999px; padding: 2px 8px; font-size: 0.75rem; font-weight: 600;'>
                                {sent_label.upper()} ({rev.get('sentiment_score', 0.0):+.2f})
                            </span>
                        </div>
                        <div style='margin-top: 0.4rem; color: #E8EAED; font-size: 0.9rem;'>
                            "{rev.get('review_text', '')}"
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_del, _ = st.columns([1, 6])
                    with c_del:
                        if st.button("🗑️ Delete", key=f"del_rev_{rid}", use_container_width=True):
                            del_r_res = delete_review(rid, admin_id=admin_id)
                            if del_r_res.get("success"):
                                st.toast("Review deleted.")
                                st.rerun()
                            else:
                                st.error("Failed to delete review.")

                    st.markdown("<hr style='margin: 4px 0 10px 0; border: none; border-top: 1px solid rgba(108,99,255,0.1);'>", unsafe_allow_html=True)

    # Global Sentiment Re-Analysis Section
    st.markdown("---")
    st.markdown("#### 🤖 Batch VADER Sentiment Re-Analysis")
    st.markdown("Run a full NLP sentiment re-scoring pass across all reviews in the database to recalibrate sentiment metrics.")

    if st.button("🔄 Execute Full Sentiment Recalibration", type="secondary"):
        with st.spinner("Analyzing review sentiment scores using NLTK VADER..."):
            sent_res = batch_analyze_and_update(batch_size=200)

        st.success(
            f"✅ Batch Sentiment Analysis Completed! Total reviews processed: **{sent_res.get('total_updated', 0)}**"
        )
        log_admin_action(admin_id, "batch_sentiment_analysis", f"Recalibrated {sent_res.get('total_updated', 0)} reviews.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9AA3B2; font-size:0.8rem;'>
    🛡️ <b>LocalLens Administration Suite</b> &nbsp;|&nbsp;
    Enterprise session secured &nbsp;|&nbsp; Operating as <b>{0}</b>
</div>
""".format(admin_username), unsafe_allow_html=True)
