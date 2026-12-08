"""
evaluate.py - Offline evaluation of the LocalLens recommender
==============================================================
Run from the project root (next to app.py), AFTER the database is seeded:

    python evaluate.py

What it does
------------
* Uses 20 test queries. For each one, the EXPECTED criteria (category, city,
  budget, facilities, minimum rating) are written by hand below, independently
  of what the query parser outputs.
* Builds graded relevance labels straight from the database:
      2 = business meets ALL expected criteria      (ideal result)
      1 = right category (and city) but misses another criterion
      0 = anything else
* Compares four ranking systems on the same queries:
      Random            - random order of all businesses
      Top-Rated         - popularity baseline: highest star rating overall
      TF-IDF Only       - ranks by text-similarity score only
      LocalLens Hybrid  - your weighted multi-factor score (real VADER sentiment)
* Reports Precision@5, NDCG@5, MRR and query-parsing accuracy.
* Saves results to data/evaluation_results.csv, data/evaluation_per_query.csv
  and data/evaluation_chart.png (use these in your report / PPT).

Edit the QUERIES list to add or change test queries.
"""

import os
import sys
import math
import random
import logging

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.disable(logging.WARNING)

K = 5
N_RANDOM_TRIALS = 50
random.seed(7)

# ---------------------------------------------------------------------------
# Test queries with hand-written expected criteria
#   budget     -> expected price_min <= budget
#   facilities -> all must be present
#   min_rating -> expected rating >= value
# ---------------------------------------------------------------------------
QUERIES = [
    {"q": "Affordable cafes in Bangalore with Wi-Fi under 500", "category": "Cafes", "city": "Bangalore", "budget": 500, "facilities": ["Wi-Fi"]},
    {"q": "Cheap cafe in Pune", "category": "Cafes", "city": "Pune", "budget": 300},
    {"q": "Good restaurants in Mumbai with parking", "category": "Restaurants", "city": "Mumbai", "facilities": ["Parking"], "min_rating": 4.0},
    {"q": "Restaurant in Delhi with AC and card payment", "category": "Restaurants", "city": "Delhi", "facilities": ["AC", "Card Payment"]},
    {"q": "Gym in Hyderabad with parking", "category": "Gyms", "city": "Hyderabad", "facilities": ["Parking"]},
    {"q": "Best rated gym in Chennai", "category": "Gyms", "city": "Chennai", "min_rating": 4.2},
    {"q": "Budget hotel in Jaipur", "category": "Hotels", "city": "Jaipur", "budget": 1500},
    {"q": "Hotel in Kolkata with wifi and AC", "category": "Hotels", "city": "Kolkata", "facilities": ["Wi-Fi", "AC"]},
    {"q": "Salon in Bangalore under 700", "category": "Salons", "city": "Bangalore", "budget": 700},
    {"q": "Top rated salon in Mumbai", "category": "Salons", "city": "Mumbai", "min_rating": 4.2},
    {"q": "Pharmacy in Delhi with card payment", "category": "Pharmacies", "city": "Delhi", "facilities": ["Card Payment"]},
    {"q": "Hospital in Pune with parking", "category": "Hospitals", "city": "Pune", "facilities": ["Parking"]},
    {"q": "Supermarket in Hyderabad with parking and AC", "category": "Supermarkets", "city": "Hyderabad", "facilities": ["Parking", "AC"]},
    {"q": "Electronics shop in Chennai with card payment", "category": "Electronics", "city": "Chennai", "facilities": ["Card Payment"]},
    {"q": "Bakery in Kolkata under 300", "category": "Bakeries", "city": "Kolkata", "budget": 300},
    {"q": "Best bakery in Jaipur", "category": "Bakeries", "city": "Jaipur", "min_rating": 4.2},
    {"q": "Spectacle shop in Pune", "category": "Opticals", "city": "Pune"},
    {"q": "Optical store in Bangalore with card payment", "category": "Opticals", "city": "Bangalore", "facilities": ["Card Payment"]},
    {"q": "Sunglasses and eye test in Delhi", "category": "Opticals", "city": "Delhi"},
    {"q": "Cafe in Mumbai with outdoor seating and wifi", "category": "Cafes", "city": "Mumbai", "facilities": ["Outdoor Seating", "Wi-Fi"]},
]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def precision_at_k(ranked_ids, grades, k=K):
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return sum(1 for i in top if grades.get(i, 0) == 2) / k


def dcg(gains):
    return sum((2 ** g - 1) / math.log2(pos + 2) for pos, g in enumerate(gains))


def ndcg_at_k(ranked_ids, grades, k=K):
    gains = [grades.get(i, 0) for i in ranked_ids[:k]]
    ideal = sorted(grades.values(), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def mrr(ranked_ids, grades):
    for pos, i in enumerate(ranked_ids, start=1):
        if grades.get(i, 0) == 2:
            return 1.0 / pos
    return 0.0


def facilities_of(biz):
    return {f.strip().lower() for f in (biz.get("facilities") or "").split(",") if f.strip()}


def build_grades(spec, businesses):
    """Graded relevance from the hand-written expected criteria."""
    grades = {}
    for b in businesses:
        cat_ok = b["category"] == spec["category"]
        city_ok = (not spec.get("city")) or b["city"] == spec["city"]
        if not (cat_ok and city_ok):
            grades[b["id"]] = 0
            continue
        ok = True
        if spec.get("budget") is not None and (b.get("price_min") or 0) > spec["budget"]:
            ok = False
        if spec.get("min_rating") is not None and (b.get("rating") or 0) < spec["min_rating"]:
            ok = False
        need = {f.lower() for f in spec.get("facilities", [])}
        if need and not need.issubset(facilities_of(b)):
            ok = False
        grades[b["id"]] = 2 if ok else 1
    return grades


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_businesses_and_sentiment():
    from database.db import get_db
    from database.models import Business, Review
    from sqlalchemy import func

    with get_db() as db:
        rows = db.query(Business).filter(Business.is_active == True).all()
        businesses = [{
            "id": b.id, "name": b.name, "category": b.category or "", "city": b.city or "",
            "area": b.area or "", "address": b.address or "",
            "latitude": b.latitude, "longitude": b.longitude,
            "rating": float(b.rating or 0), "review_count": int(b.review_count or 0),
            "price_range": b.price_range or "",
            "price_min": float(b.price_min or 0), "price_max": float(b.price_max or 9999),
            "facilities": b.facilities or "", "services": b.services or "",
            "opening_hours": b.opening_hours or "", "description": b.description or "",
        } for b in rows]
        sent_rows = db.query(Review.business_id, func.avg(Review.sentiment_score)).group_by(Review.business_id).all()
    sentiment = {bid: ((avg or 0.0) + 1) / 2 * 100 for bid, avg in sent_rows}  # compound -1..1 -> 0..100
    return businesses, sentiment


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    from modules.query_processor import process_query
    from modules.recommendation_engine import RecommendationEngine

    businesses, sentiment = load_businesses_and_sentiment()
    if not businesses:
        print("No businesses in the database. Run the app once to seed it.")
        return
    all_ids = [b["id"] for b in businesses]
    top_rated = [b["id"] for b in sorted(businesses, key=lambda x: (x["rating"], x["review_count"]), reverse=True)]

    engine = RecommendationEngine()
    engine.fit(businesses)
    w = engine.weights

    systems = ["Random", "Top-Rated", "TF-IDF Only", "LocalLens Hybrid"]
    per_query_rows, totals = [], {s: {"P@5": [], "NDCG@5": [], "MRR": []} for s in systems}
    parse_hits = {"category": 0, "city": 0}
    used = 0

    for spec in QUERIES:
        grades = build_grades(spec, businesses)
        n_ideal = sum(1 for g in grades.values() if g == 2)
        if n_ideal == 0:
            print(f"[skip] no ideal result exists in the data for: {spec['q']}")
            continue
        used += 1

        parsed = process_query(spec["q"])
        parse_hits["category"] += int(parsed.category == spec["category"])
        parse_hits["city"] += int(parsed.city == spec.get("city"))

        cands = engine.recommend(parsed, top_n=len(businesses))

        # TF-IDF only
        tfidf_rank = [c["id"] for c in sorted(cands, key=lambda c: c.get("similarity_score", 0), reverse=True)]

        # Hybrid with real sentiment (same formula as search_engine.py step 6)
        def hybrid_score(c):
            sent = sentiment.get(c["id"], 50.0)
            return (w.get("similarity", 0.30) * c.get("similarity_score", 0) +
                    w.get("budget", 0.20) * c.get("budget_score", 0) +
                    w.get("rating", 0.15) * c.get("rating_score", 0) +
                    w.get("sentiment", 0.15) * sent +
                    w.get("location", 0.10) * c.get("location_score", 0) +
                    w.get("facilities", 0.10) * c.get("facility_score", 0))
        hybrid_rank = [c["id"] for c in sorted(cands, key=hybrid_score, reverse=True)]

        # Random: average over many shuffles
        rnd = {"P@5": 0.0, "NDCG@5": 0.0, "MRR": 0.0}
        for _ in range(N_RANDOM_TRIALS):
            order = random.sample(all_ids, len(all_ids))
            rnd["P@5"] += precision_at_k(order, grades) / N_RANDOM_TRIALS
            rnd["NDCG@5"] += ndcg_at_k(order, grades) / N_RANDOM_TRIALS
            rnd["MRR"] += mrr(order, grades) / N_RANDOM_TRIALS

        scored = {
            "Random": rnd,
            "Top-Rated": {"P@5": precision_at_k(top_rated, grades), "NDCG@5": ndcg_at_k(top_rated, grades), "MRR": mrr(top_rated, grades)},
            "TF-IDF Only": {"P@5": precision_at_k(tfidf_rank, grades), "NDCG@5": ndcg_at_k(tfidf_rank, grades), "MRR": mrr(tfidf_rank, grades)},
            "LocalLens Hybrid": {"P@5": precision_at_k(hybrid_rank, grades), "NDCG@5": ndcg_at_k(hybrid_rank, grades), "MRR": mrr(hybrid_rank, grades)},
        }
        for s in systems:
            for m in ("P@5", "NDCG@5", "MRR"):
                totals[s][m].append(scored[s][m])
            per_query_rows.append({"query": spec["q"], "system": s, "ideal_results_in_data": n_ideal,
                                   **{m: round(scored[s][m], 3) for m in ("P@5", "NDCG@5", "MRR")}})

    if used == 0:
        print("No usable queries. Check that your data covers the cities/categories in QUERIES.")
        return

    import pandas as pd
    summary = pd.DataFrame([
        {"System": s, **{m: round(sum(v) / len(v), 3) for m, v in totals[s].items()}} for s in systems
    ])
    print(f"\nEvaluated {used} queries on {len(businesses)} businesses (K={K})\n")
    print(summary.to_string(index=False))
    print(f"\nQuery parsing accuracy: category {parse_hits['category']}/{used} "
          f"({100 * parse_hits['category'] / used:.0f}%), city {parse_hits['city']}/{used} "
          f"({100 * parse_hits['city'] / used:.0f}%)")

    out_dir = os.path.join(PROJECT_ROOT, "data")
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "evaluation_results.csv"), index=False)
    pd.DataFrame(per_query_rows).to_csv(os.path.join(out_dir, "evaluation_per_query.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ax = summary.set_index("System")[["P@5", "NDCG@5", "MRR"]].plot(kind="bar", figsize=(8, 4.5), rot=15)
        ax.set_title(f"Ranking quality on {used} test queries")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "evaluation_chart.png"), dpi=160)
        print("\nSaved: data/evaluation_results.csv, data/evaluation_per_query.csv, data/evaluation_chart.png")
    except Exception as e:
        print(f"(Chart not saved: {e})")


if __name__ == "__main__":
    main()
