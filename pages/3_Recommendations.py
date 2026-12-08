import os, sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import html
import plotly.graph_objects as go
from sqlalchemy import func

from modules.search_engine import natural_language_search
from modules.explanation_engine import get_recommendation_quality_label
from modules.personalization import add_favourite, is_favourite, remove_favourite, get_personalized_query_defaults
from database.db import SessionLocal
from database import models
from config import CATEGORIES, INDIAN_CITIES, FACILITIES
from utils.helpers import display_rating_stars, format_facilities_badges
from utils.location_utils import display_map_in_streamlit

# Page configuration
st.set_page_config(page_title="🤖 AI Recommendations | LocalLens", page_icon="🤖", layout="wide")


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

if "search_results" not in st.session_state:
    st.session_state.search_results = []

if "last_query" not in st.session_state:
    st.session_state.last_query = ""

if "compare_list" not in st.session_state:
    st.session_state.compare_list = []

user_id = st.session_state.user.get("id") if st.session_state.get("user") else None

# Check for personalized preferences if user logged in
pref_defaults = get_personalized_query_defaults(user_id) if user_id else {}

# ---------------------------------------------------------------------------
# Header Section
# ---------------------------------------------------------------------------
st.markdown("# 🤖 AI-Powered Recommendations")
st.markdown(
    "<p style='color:#9AA3B2; font-size:1.05rem; margin-top:-10px;'>"
    "Hybrid AI engine combining NLTK natural language parsing, TF-IDF vector similarity, "
    "multi-factor weighted scoring, and transparent explanations."
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Query Input & Filter Override Form
# ---------------------------------------------------------------------------
default_query_text = st.session_state.get("last_query", "")

EXAMPLE_QUERIES = [
    "Affordable cafes in Bangalore with Wi-Fi under ₹500",
    "Spectacle shop in Pune",
    "Gym in Mumbai with parking and AC",
    "Pharmacy in Delhi with home delivery",
]
st.markdown("<div class='section-caption'>✨ Try an example:</div>", unsafe_allow_html=True)
_ex_cols = st.columns(len(EXAMPLE_QUERIES))
for _i, (_col, _ex) in enumerate(zip(_ex_cols, EXAMPLE_QUERIES)):
    with _col:
        if st.button(_ex, key=f"example_q_{_i}", use_container_width=True):
            st.session_state["last_query"] = _ex
            st.rerun()
default_query_text = st.session_state.get("last_query", "")

with st.container():
    query_input = st.text_area(
        label="💬 Describe what you're looking for...",
        value=default_query_text,
        placeholder='e.g. "Affordable cafes in Bangalore with Wi-Fi, good reviews and peaceful atmosphere under ₹500"',
        height=100,
        help="Use natural conversational English. Mention category, city, budget, amenities, or atmosphere.",
    )

    col_cat, col_city, col_budget = st.columns(3)

    with col_cat:
        cat_default_index = 0
        if pref_defaults.get("category") and pref_defaults["category"] in CATEGORIES:
            cat_default_index = CATEGORIES.index(pref_defaults["category"]) + 1

        selected_cat_override = st.selectbox(
            "🏷️ Category Override",
            options=["Auto-detect"] + CATEGORIES,
            index=cat_default_index,
            help="Forces matching to a specific category or auto-detects from description.",
        )

    with col_city:
        city_default_index = 0
        if pref_defaults.get("city") and pref_defaults["city"] in INDIAN_CITIES:
            city_default_index = INDIAN_CITIES.index(pref_defaults["city"]) + 1

        selected_city_override = st.selectbox(
            "📍 City Override",
            options=["Auto-detect"] + INDIAN_CITIES,
            index=city_default_index,
            help="Forces matching to a specific city or auto-detects from description.",
        )

    with col_budget:
        budget_default_val = pref_defaults.get("budget_max") or 0
        selected_budget_override = st.number_input(
            "💰 Max Budget (₹)",
            min_value=0,
            max_value=25000,
            value=int(budget_default_val),
            step=100,
            help="Set upper budget limit (₹). Leave at 0 to auto-detect from text.",
        )

    col_fac, col_topn = st.columns([3, 1])

    with col_fac:
        default_facs = [f for f in pref_defaults.get("facilities", []) if f in FACILITIES]
        selected_facilities = st.multiselect(
            "🛠️ Required Facilities",
            options=FACILITIES,
            default=default_facs,
            help="Select facilities that must be provided.",
        )

    with col_topn:
        top_n = st.slider("Top Results", min_value=5, max_value=20, value=10, step=1)

    search_button = st.button("🔍 Find Recommendations", use_container_width=True)

# ---------------------------------------------------------------------------
# Auto-run Check (from Home page quick search)
# ---------------------------------------------------------------------------
should_run_search = search_button
if (
    st.session_state.get("last_query")
    and st.session_state.get("last_executed_query") != st.session_state["last_query"]
    and not search_button
):
    should_run_search = True

# ---------------------------------------------------------------------------
# Recommendation Search Execution
# ---------------------------------------------------------------------------
if should_run_search:
    active_query = query_input.strip() or st.session_state.get("last_query", "").strip()

    if not active_query:
        st.warning("Please describe what kind of business or service you are searching for.")
    else:
        # Build effective query incorporating explicit overrides
        query_supplements = []
        if selected_cat_override != "Auto-detect" and selected_cat_override.lower() not in active_query.lower():
            query_supplements.append(f"category {selected_cat_override}")
        if selected_city_override != "Auto-detect" and selected_city_override.lower() not in active_query.lower():
            query_supplements.append(f"in {selected_city_override}")
        if selected_budget_override > 0 and "under" not in active_query.lower() and "below" not in active_query.lower():
            query_supplements.append(f"under ₹{selected_budget_override}")
        if selected_facilities:
            missing_facs = [f for f in selected_facilities if f.lower() not in active_query.lower()]
            if missing_facs:
                query_supplements.append(f"with {', '.join(missing_facs)}")

        effective_query = f"{active_query} {' '.join(query_supplements)}".strip()

        with st.spinner("🤖 AI Recommendation Engine analyzing businesses & reviews..."):
            response = natural_language_search(
                query=effective_query,
                user_id=user_id,
                top_n=top_n,
            )

        st.session_state.search_results = response.get("results", [])
        st.session_state.parsed_query_info = response.get("parsed_query", {})
        st.session_state.search_warnings = response.get("warnings", [])
        st.session_state.last_query = active_query
        st.session_state.last_executed_query = active_query

# ---------------------------------------------------------------------------
# Display Results & Diagnostics
# ---------------------------------------------------------------------------
results = st.session_state.get("search_results", [])
parsed_info = st.session_state.get("parsed_query_info", {})
warnings = st.session_state.get("search_warnings", [])

if st.session_state.get("last_executed_query"):
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # 1. Parsed Query Intelligence Expander
    with st.expander("🧠 Natural Language Understanding (NLU) Breakdown", expanded=False):
        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        with c_p1:
            st.markdown(f"**🏷️ Category:** `{parsed_info.get('category') or 'Auto / All'}`")
            st.markdown(f"**📍 City:** `{parsed_info.get('city') or 'Auto / All'}`")
        with c_p2:
            st.markdown(f"**🏘️ Area / Locality:** `{parsed_info.get('area') or 'Not specified'}`")
            b_max = parsed_info.get("budget_max")
            st.markdown(f"**💰 Max Budget:** `{f'₹{b_max}' if b_max else 'Any'}`")
        with c_p3:
            facs = parsed_info.get("facilities", [])
            st.markdown(f"**🛠️ Facilities:** `{', '.join(facs) if facs else 'None required'}`")
            st.markdown(f"**😊 Review Tone:** `{parsed_info.get('sentiment_preference') or 'Any'}`")
        with c_p4:
            conf = parsed_info.get("confidence_score", 0.0)
            st.markdown(f"**🎯 Extraction Confidence:** `{int(conf * 100)}%`")
            st.markdown(f"**🔑 Keywords:** `{', '.join(parsed_info.get('keywords', [])[:4]) or '—'}`")

    # 2. NLP Warnings
    if warnings:
        for w in warnings:
            st.info(f"💡 Note: {w}")

    # 3. Results Header
    count_label = f"Showing Top {len(results)} Recommendations" if results else "No Recommendations Found"
    st.markdown(f"### 🎯 {count_label}")

    if not results:
        st.markdown("""
        <div style="text-align: center; padding: 40px 20px; background-color: rgba(26,29,46,0.6);
                    border: 2px dashed rgba(108,99,255,0.3); border-radius: 14px; margin: 20px 0;">
            <div style="font-size: 3rem; margin-bottom: 10px;">🔍</div>
            <div style="font-size: 1.2rem; font-weight: 700; color: #E8EAED; margin-bottom: 8px;">
                No matching businesses found for this specific combination.
            </div>
            <div style="font-size: 0.9rem; color: #9AA3B2; max-width: 500px; margin: 0 auto; line-height: 1.6;">
                💡 <b>Try the following suggestions:</b><br>
                • Broaden or increase your maximum budget.<br>
                • Try a larger metropolitan city (e.g. Bangalore, Mumbai, Delhi).<br>
                • Reduce required facility constraints (e.g. uncheck strict amenities).<br>
                • Use general business types like "restaurants" or "cafes".
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Render each recommended business
        for rank, b in enumerate(results, start=1):
            score = float(b.get("recommendation_score", 0.0))
            name = html.escape(b.get("name", "Business"))
            category = html.escape(b.get("category", "General"))
            city = html.escape(b.get("city", ""))
            area = html.escape(b.get("area", ""))
            location_str = f"{area}, {city}" if area and city else (city or area or "India")
            rating = float(b.get("rating", 0.0))
            review_count = int(b.get("review_count", 0))
            price_display = html.escape(b.get("price_range") or "Pricing varies")
            facilities = b.get("facilities", "")

            # Score color styling
            if score >= 80:
                badge_class = "score-excellent"
                badge_title = "Excellent Match"
            elif score >= 65:
                badge_class = "score-good"
                badge_title = "Good Match"
            elif score >= 50:
                badge_class = "score-fair"
                badge_title = "Fair Match"
            else:
                badge_class = "score-low"
                badge_title = "Moderate Match"

            # Ring colour by score band
            ring_color = {"score-excellent": "#43E97B", "score-good": "#6C63FF",
                          "score-fair": "#FFC107", "score-low": "#FF6584"}[badge_class]
            rank_cls = "rank-badge top" if rank <= 3 else "rank-badge"

            # Lightweight factor bars (HTML, much faster than one Plotly chart per result)
            score_factors = [
                ("Query Similarity", float(b.get("similarity_score", 0.0)), "#3B82F6"),
                ("Budget Fit", float(b.get("budget_score", 0.0)), "#10B981"),
                ("Star Rating", float(b.get("rating_score", 0.0)), "#F59E0B"),
                ("Review Sentiment", float(b.get("sentiment_score", 0.0)), "#8B5CF6"),
                ("Location Fit", float(b.get("location_score", 0.0)), "#EC4899"),
                ("Facilities Fit", float(b.get("facility_score", 0.0)), "#14B8A6"),
            ]
            bars_html = "".join(
                f"<div class='factor-row'><div class='factor-label'>{lbl}</div>"
                f"<div class='factor-track'><div class='factor-fill' "
                f"style='width:{max(0.0, min(val, 100.0)):.0f}%; background:{col};'></div></div>"
                f"<div class='factor-val'>{val:.0f}%</div></div>"
                for lbl, val, col in score_factors
            )

            # Outer Card Container
            with st.container():
                st.markdown(f"""
                <div class='business-card'>
                    <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;'>
                        <div style='display: flex; align-items: center; gap: 10px; flex-wrap: wrap;'>
                            <span class='{rank_cls}'>#{rank}</span>
                            <span class='business-card-title' style='margin: 0;'>{name}</span>
                            <span class='business-card-category'>{category}</span>
                        </div>
                        <span class='score-badge {badge_class}'>{badge_title}</span>
                    </div>
                    <div class='business-card-location'>📍 <b>{location_str}</b> &nbsp;|&nbsp; 💰 <b>{price_display}</b></div>
                    <div style='margin: 6px 0;'>
                        <span style='font-size: 0.95rem; font-weight: 600;'>{display_rating_stars(rating)}</span>
                        <span style='color: #9AA3B2; font-size: 0.82rem;'> · ({review_count} reviews)</span>
                    </div>
                    <div style='margin-top: 6px;'>
                        {format_facilities_badges(facilities)}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                col_chart, col_actions = st.columns([3, 1])

                with col_chart:
                    st.markdown(f"<div style='padding-top:6px;'>{bars_html}</div>", unsafe_allow_html=True)

                with col_actions:
                    st.markdown(
                        f"<div class='score-ring' style='--p:{min(score, 100):.0f}; --c:{ring_color};'>"
                        f"<span>{score:.0f}%</span></div>"
                        f"<div class='score-ring-label'>Match score</div>",
                        unsafe_allow_html=True,
                    )
                    # Compare Button
                    already_in_compare = b.get("id") in st.session_state.compare_list
                    comp_text = "✅ In Compare" if already_in_compare else "⚖️ Compare"
                    if st.button(comp_text, key=f"rec_comp_{b.get('id', rank)}", use_container_width=True):
                        if already_in_compare:
                            st.session_state.compare_list = [bid for bid in st.session_state.compare_list
                                if bid != b.get("id")]
                            st.toast(f"Removed {name} from compare.")
                            st.rerun()
                        else:
                            if len(st.session_state.compare_list) >= 3:
                                st.warning("Compare limit reached (max 3).")
                            else:
                                st.session_state.compare_list.append(b["id"])
                                st.toast(f"Added {name} to compare!")
                                st.rerun()

                    # Favourites Button
                    is_fav = is_favourite(user_id, b.get("id")) if user_id else False
                    fav_text = "❤️ Saved" if is_fav else "🤍 Favourite"
                    if st.button(fav_text, key=f"rec_fav_{b.get('id', rank)}", use_container_width=True):
                        if not st.session_state.logged_in:
                            st.info("Log in from Home page to bookmark favourites.")
                        else:
                            if is_fav:
                                rem = remove_favourite(user_id, b.get("id"))
                                st.toast(rem.get("message", "Removed from favourites."))
                            else:
                                add = add_favourite(user_id, b.get("id"))
                                st.toast(add.get("message", "Saved to favourites!"))
                            st.rerun()

                # Detailed AI Explanation Expander
                exp = b.get("explanation", {})
                with st.expander(f"💡 Why this recommendation for '{name}'?", expanded=False):
                    if exp.get("main_explanation"):
                        st.markdown(f"""
                        <div class='explanation-card'>
                            <span style='color: #B4B8FF; font-weight: 600;'>AI Rationale:</span> {exp['main_explanation']}
                        </div>
                        """, unsafe_allow_html=True)

                    c_pos, c_con = st.columns(2)

                    with c_pos:
                        st.markdown("##### ✅ Highlights & Matches")
                        positives = exp.get("positives", [])
                        if positives:
                            for p in positives:
                                st.markdown(f"<div class='positive-chip'>{html.escape(p)}</div>", unsafe_allow_html=True)
                        else:
                            st.caption("No specific highlights generated.")

                    with c_con:
                        st.markdown("##### ⚠️ Trade-offs & Considerations")
                        concerns = exp.get("concerns", [])
                        if concerns:
                            for c in concerns:
                                st.markdown(f"<div class='concern-chip'>{html.escape(c)}</div>", unsafe_allow_html=True)
                        else:
                            st.caption("No notable concerns detected.")

                    # Match Breakdown Table
                    breakdown = exp.get("match_breakdown", {})
                    if breakdown:
                        st.markdown("<hr style='margin: 10px 0; border: none; border-top: 1px solid rgba(108,99,255,0.15);'>", unsafe_allow_html=True)
                        st.markdown("##### 📊 Detailed Score Weights")
                        bd_cols = st.columns(len(breakdown))
                        for col, (m_label, m_val) in zip(bd_cols, breakdown.items()):
                            with col:
                                st.caption(m_label)
                                st.markdown(f"**{m_val}**")

                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        # -------------------------------------------------------------------
        # Map of all recommended businesses
        # -------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🗺️ Recommendations on the Map")
        try:
            display_map_in_streamlit(results, height=450)
        except Exception as map_err:
            st.caption(f"Map unavailable for these results ({map_err}).")

        # -------------------------------------------------------------------
        # Evaluation Metrics Section
        # -------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🔬 Result Consistency Metrics")
        st.markdown(
            "<p class='section-caption'>"
            "A business counts as 'relevant' when it matches the category and city parsed from your query. "
            "These are proxy metrics that check the engine follows your criteria; they are not "
            "human-labelled relevance judgements."
            "</p>",
            unsafe_allow_html=True,
        )

        with SessionLocal() as db:
            total_active_db = (
                db.query(func.count(models.Business.id))
                .filter(models.Business.is_active == True)
                .scalar()
                or 1
            )

            # Define relevant set: businesses matching detected category and city or high-rated
            query_rel = db.query(models.Business.id).filter(models.Business.is_active == True)
            if parsed_info.get("category"):
                query_rel = query_rel.filter(models.Business.category.ilike(parsed_info["category"]))
            if parsed_info.get("city"):
                query_rel = query_rel.filter(models.Business.city.ilike(parsed_info["city"]))

            relevant_ids = set([r[0] for r in query_rel.all()])
            if not relevant_ids:
                # Fallback to high rating businesses (rating >= 4.0)
                relevant_ids = set([
                    r[0]
                    for r in db.query(models.Business.id)
                    .filter(models.Business.is_active == True, models.Business.rating >= 4.0)
                    .all()
                ])

        rec_ids = [b["id"] for b in results if "id" in b]
        top_5_ids = rec_ids[:5]

        # Precision@5: Fraction of top-5 recommendations that are relevant
        hits_5 = sum(1 for bid in top_5_ids if bid in relevant_ids)
        precision_at_5 = (hits_5 / 5.0) * 100.0 if top_5_ids else 0.0

        # Recall@5: Fraction of all relevant catalog items captured in top-5
        recall_at_5 = (hits_5 / float(len(relevant_ids))) * 100.0 if relevant_ids else 0.0

        # Coverage: Catalog proportion recommended in this response
        coverage_pct = (len(set(rec_ids)) / float(total_active_db)) * 100.0

        m1, m2, m3 = st.columns(3)

        with m1:
            st.markdown(f"""
            <div class='stat-card'>
                <div style='font-size: 0.85rem; color: #9AA3B2; font-weight: 600; text-transform: uppercase;'>Precision@5</div>
                <div class='stat-number'>{precision_at_5:.1f}%</div>
                <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 4px;'>
                    Fraction of top-5 results strictly relevant to parsed user criteria.
                </div>
            </div>
            """, unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
            <div class='stat-card'>
                <div style='font-size: 0.85rem; color: #9AA3B2; font-weight: 600; text-transform: uppercase;'>Recall@5</div>
                <div class='stat-number'>{recall_at_5:.1f}%</div>
                <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 4px;'>
                    Portion of the relevant catalog captured in top-5 ranks ({hits_5}/{len(relevant_ids)} relevant).
                </div>
            </div>
            """, unsafe_allow_html=True)

        with m3:
            st.markdown(f"""
            <div class='stat-card'>
                <div style='font-size: 0.85rem; color: #9AA3B2; font-weight: 600; text-transform: uppercase;'>Catalog Coverage</div>
                <div class='stat-number'>{coverage_pct:.1f}%</div>
                <div style='font-size: 0.8rem; color: #9AA3B2; margin-top: 4px;'>
                    Percentage of active business catalog surfaced in this response ({len(set(rec_ids))}/{total_active_db}).
                </div>
            </div>
            """, unsafe_allow_html=True)
