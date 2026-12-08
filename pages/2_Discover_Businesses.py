import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import html

from modules.business_manager import search_businesses
from modules.personalization import add_favourite, is_favourite, remove_favourite
from utils.helpers import (
    display_business_card,
    format_facilities_badges,
    display_rating_stars,
    show_empty_state,
    paginate_list,
)
from utils.location_utils import display_map_in_streamlit
from config import CATEGORIES, INDIAN_CITIES, PRICE_RANGES, FACILITIES

# Page configuration
st.set_page_config(page_title="🔍 Discover Businesses | LocalLens", page_icon="🔍", layout="wide")


def load_css():
    css_path = os.path.join(PROJECT_ROOT, "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

# Session State Initialization
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None
    st.session_state.role = "guest"

if "compare_list" not in st.session_state:
    st.session_state.compare_list = []

user_id = st.session_state.user.get("id") if st.session_state.get("user") else None

# ---------------------------------------------------------------------------
# Header Section
# ---------------------------------------------------------------------------
st.markdown("# 🔍 Discover Businesses")
st.markdown(
    "<p style='color:#9AA3B2; font-size:1.05rem; margin-top:-10px;'>"
    "Browse verified local establishments across Indian cities. Filter by category, budget tier, amenities, and ratings."
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Sidebar Filters Panel
# ---------------------------------------------------------------------------
def _reset_filters():
    """Reset every filter widget to its default value."""
    st.session_state["f_search"] = ""
    st.session_state["f_cat"] = "All"
    st.session_state["f_city"] = "All"
    st.session_state["f_price"] = "All"
    st.session_state["f_rating"] = 0.0
    st.session_state["f_facs"] = []
    st.session_state["discover_page"] = 1


with st.sidebar:
    st.markdown("### 🎛️ Filter Businesses")

    search_text = st.text_input(
        "🔎 Search Keyword",
        placeholder="Search name, area, or description...",
        help="Matches keywords against business name, description, address, or neighbourhood.",
        key="f_search",
    )

    selected_category = st.selectbox(
        "🏷️ Category",
        options=["All"] + CATEGORIES,
        key="f_cat",
    )

    selected_city = st.selectbox(
        "📍 City",
        options=["All"] + INDIAN_CITIES,
        key="f_city",
    )

    selected_price = st.selectbox(
        "💰 Price Range",
        options=["All"] + PRICE_RANGES,
        key="f_price",
    )

    min_rating = st.slider(
        "⭐ Minimum Rating",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.1,
        format="%.1f ⭐",
        key="f_rating",
    )

    selected_facilities = st.multiselect(
        "🛠️ Amenities & Facilities",
        options=FACILITIES,
        help="Select amenities the business must provide.",
        key="f_facs",
    )

    st.caption("Filters apply instantly.")
    st.button("🔄 Reset All Filters", use_container_width=True, on_click=_reset_filters)

# ---------------------------------------------------------------------------
# Query Database & Filter Results
# ---------------------------------------------------------------------------
cat_param = None if selected_category == "All" else selected_category
city_param = None if selected_city == "All" else selected_city
price_param = None if selected_price == "All" else selected_price

raw_results = search_businesses(
    query=search_text if search_text.strip() else None,
    category=cat_param,
    city=city_param,
    price_range=price_param,
    min_rating=min_rating if min_rating > 0 else None,
)

# Apply facility filtering in Python (checks that all selected facilities exist)
if selected_facilities:
    filtered_results = []
    for b in raw_results:
        b_facs = [f.strip().lower() for f in (b.get("facilities") or "").split(",") if f.strip()]
        if all(sf.lower() in b_facs for sf in selected_facilities):
            filtered_results.append(b)
    businesses = filtered_results
else:
    businesses = raw_results

# ---------------------------------------------------------------------------
# Sorting Controls & Results Count
# ---------------------------------------------------------------------------
header_col1, header_col2 = st.columns([3, 2])

with header_col1:
    count_badge = f"<span class='score-badge score-good'>Found {len(businesses)} establishments</span>"
    active_filters = []
    if selected_category != "All":
        active_filters.append(selected_category)
    if selected_city != "All":
        active_filters.append(selected_city)
    if min_rating > 0:
        active_filters.append(f"⭐ {min_rating}+")
    if selected_price != "All":
        active_filters.append(selected_price)

    filter_desc = f" matching {', '.join(active_filters)}" if active_filters else ""
    st.markdown(f"{count_badge} <span style='color:#9AA3B2; margin-left:8px; font-size:0.9rem;'>{filter_desc}</span>", unsafe_allow_html=True)

with header_col2:
    sort_option = st.selectbox(
        "Sort By",
        options=[
            "Rating: High to Low",
            "Name: A to Z",
            "Price: Low to High",
            "Reviews: Most to Least",
        ],
        label_visibility="collapsed",
    )

# Apply Sorting
if sort_option == "Rating: High to Low":
    businesses.sort(key=lambda x: (x.get("rating") or 0.0, x.get("review_count") or 0), reverse=True)
elif sort_option == "Name: A to Z":
    businesses.sort(key=lambda x: (x.get("name") or "").lower())
elif sort_option == "Price: Low to High":
    businesses.sort(key=lambda x: x.get("price_min") if x.get("price_min") is not None else 999999)
elif sort_option == "Reviews: Most to Least":
    businesses.sort(key=lambda x: x.get("review_count") or 0, reverse=True)

# Reset pagination when filters or sort change
filter_sig = f"{selected_category}_{selected_city}_{selected_price}_{min_rating}_{search_text}_{selected_facilities}_{sort_option}"
if st.session_state.get("discover_filter_signature") != filter_sig:
    st.session_state.discover_filter_signature = filter_sig
    st.session_state.discover_page = 1

if businesses:
    _avg = sum((b.get("rating") or 0.0) for b in businesses) / len(businesses)
    _cities = len({b.get("city") for b in businesses if b.get("city")})
    _cats = len({b.get("category") for b in businesses if b.get("category")})
    st.markdown(
        f"<span class='pill green'>⭐ Avg rating {_avg:.1f}</span>"
        f"<span class='pill'>📍 {_cities} cities</span>"
        f"<span class='pill'>🏷️ {_cats} categories</span>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Tabs: Directory View & Map View
# ---------------------------------------------------------------------------
tab_grid, tab_map = st.tabs(["📋 Directory Cards", "🗺️ Interactive Map"])

# ---------------------------------------------------------------------------
# Tab 1: Directory Grid View
# ---------------------------------------------------------------------------
with tab_grid:
    if not businesses:
        show_empty_state("No businesses found matching your criteria.")
        st.markdown("""
        <div style='text-align: center; color: #9AA3B2; margin-top: -10px; font-size: 0.9rem;'>
            💡 Suggestions: Try choosing "All" for Category or City, lowering the rating filter, or removing facility constraints.
        </div>
        """, unsafe_allow_html=True)
    else:
        # Paginate 10 items per page
        page_items = paginate_list(businesses, page_size=10, page_key="discover_page")

        # Two-column layout
        c_left, c_right = st.columns(2)

        for idx, b in enumerate(page_items):
            target_col = c_left if idx % 2 == 0 else c_right

            with target_col:
                name = html.escape(b.get("name") or "Unnamed Business")
                category = html.escape(b.get("category") or "General")
                city = html.escape(b.get("city") or "")
                area = html.escape(b.get("area") or "")
                rating = float(b.get("rating") or 0.0)
                reviews = int(b.get("review_count") or 0)
                price_range = html.escape(b.get("price_range") or "Pricing varies")
                facilities_str = b.get("facilities") or ""
                desc = b.get("description") or "No description provided."
                desc_snippet = html.escape(desc[:130] + ("..." if len(desc) > 130 else ""))
                location_str = f"{area}, {city}" if area and city else (city or area or "India")

                # HTML Card
                card_html = f"""
                <div class='business-card'>
                    <div style='display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 6px;'>
                        <div class='business-card-title' style='margin-right: 8px;'>{name}</div>
                        <span class='business-card-category'>{category}</span>
                    </div>
                    <div class='business-card-location'>📍 {location_str}</div>
                    <div style='margin: 8px 0;'>
                        <span style='font-size: 0.95rem; font-weight: 600; color: #E8EAED;'>{display_rating_stars(rating)}</span>
                        <span style='color: #9AA3B2; font-size: 0.82rem;'> · ({reviews} reviews)</span>
                    </div>
                    <div style='font-size: 0.85rem; color: #B4B8FF; font-weight: 500; margin-bottom: 8px;'>
                        💰 {price_range}
                    </div>
                    <div style='margin-bottom: 10px;'>
                        {format_facilities_badges(facilities_str)}
                    </div>
                    <div style='font-size: 0.83rem; color: #9AA3B2; line-height: 1.45;'>
                        {desc_snippet}
                    </div>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)

                # Card Actions and Expandable Details
                with st.expander(f"🔍 More Details — {name}", expanded=False):
                    if b.get("address"):
                        st.markdown(f"🏠 **Address:** {html.escape(b['address'])}")
                    if b.get("opening_hours"):
                        st.markdown(f"🕒 **Hours:** {html.escape(b['opening_hours'])}")
                    if b.get("services"):
                        st.markdown(f"🛎️ **Services:** {html.escape(b['services'])}")
                    if b.get("description"):
                        st.markdown(f"📝 **About:** {html.escape(b['description'])}")

                    st.markdown("<hr style='margin: 8px 0; border: none; border-top: 1px solid rgba(108,99,255,0.2);'>", unsafe_allow_html=True)

                    btn_c1, btn_c2 = st.columns(2)

                    with btn_c1:
                        # Compare list button
                        already_in_compare = b["id"] in st.session_state.compare_list
                        comp_label = "✅ In Compare" if already_in_compare else "⚖️ Add to Compare"

                        if st.button(comp_label, key=f"btn_compare_{b['id']}", use_container_width=True):
                            if already_in_compare:
                                st.session_state.compare_list = [
                                    bid for bid in st.session_state.compare_list
                                    if bid != b["id"]
                                ]
                                st.toast(f"Removed {name} from compare list.")
                                st.rerun()
                            else:
                                if len(st.session_state.compare_list) >= 3:
                                    st.warning("Comparison list is full (max 3 establishments).")
                                else:
                                    st.session_state.compare_list.append(b["id"])
                                    st.toast(f"Added {name} to compare list!")
                                    st.rerun()

                    with btn_c2:
                        # Favourite toggle button
                        is_fav = is_favourite(user_id, b["id"]) if user_id else False
                        fav_label = "❤️ Saved" if is_fav else "🤍 Favourites"
                        if st.button(fav_label, key=f"btn_fav_{b['id']}", use_container_width=True):
                            if not st.session_state.logged_in:
                                st.info("Please log in from the Home page to save favourites.")
                            else:
                                if is_fav:
                                    remove_res = remove_favourite(user_id, b["id"])
                                    st.toast(remove_res.get("message", "Removed from favourites."))
                                else:
                                    add_res = add_favourite(user_id, b["id"])
                                    st.toast(add_res.get("message", "Added to favourites!"))
                                st.rerun()

# ---------------------------------------------------------------------------
# Tab 2: Map View
# ---------------------------------------------------------------------------
with tab_map:
    st.markdown("### 🗺️ Business Map View")
    st.markdown(
        f"<p style='color:#9AA3B2; font-size:0.9rem; margin-top:-8px;'>"
        f"Displaying locations for {len(businesses)} businesses matching current filters."
        "</p>",
        unsafe_allow_html=True,
    )

    if not businesses:
        show_empty_state("No business locations to show on map.")
    else:
        display_map_in_streamlit(businesses, height=550)
