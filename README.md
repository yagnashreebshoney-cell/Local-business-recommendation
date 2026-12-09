# LocalLens: AI-Powered Local Business Discovery

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?style=flat-square&logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-orange?style=flat-square&logo=scikit-learn)
![SQLite](https://img.shields.io/badge/Database-SQLite-green?style=flat-square&logo=sqlite)

An explainable recommender that ranks local businesses in Indian cities by **query similarity, budget, trustworthy ratings, review sentiment, distance and facilities**, and shows *why* each result was chosen.

*B.Tech Artificial Intelligence & Data Science project.*

---

## Overview

Most listing sites sort results by one signal, usually the star rating. A 4.9 from three reviews can beat a 4.6 from four hundred, and a place far away can beat a good one nearby. LocalLens lets you search in plain English, for example:

> *Affordable cafes in Bangalore with Wi-Fi under ₹500*

It parses the request, scores every candidate on several factors, and returns a ranked list with a score breakdown and a short explanation for each result.

**What makes it different:** the ranking is transparent. You can see how much distance, rating, reviews, price and facilities each contributed, and ratings are adjusted for how many reviews support them.

## Features

- **Natural-language search:** detects category, city, budget and required facilities from free text
- **Hybrid ranking:** TF-IDF similarity + budget fit + Bayesian rating + VADER sentiment + distance + facilities
- **Real distance:** Haversine distance from a city centre, an area or custom coordinates
- **Explainable results:** best-pick card, comparison table, score rings and per-factor bars
- **Maps:** interactive Folium map of results
- **Compare:** side-by-side comparison of up to 3 businesses
- **Accounts:** registration and login with bcrypt-hashed passwords, plus an admin role
- **Favourites and search history:** save places, re-run past searches
- **Dashboard and admin pages:** analytics and data management
- **Offline evaluation:** Precision@5, NDCG@5 and MRR against baselines

## How it works

```
Query (plain English)
   │
   ▼
Query processor ── category, city, budget, facilities
   │
   ▼
Candidate filter ── category / city / budget (with fallback)
   │
   ▼
Recommendation engine ── TF-IDF cosine similarity + factor scores
   │
   ▼
Sentiment (VADER) ── re-rank with review sentiment
   │
   ▼
Explanation engine ── strengths, concerns, factor breakdown
   │
   ▼
Ranked results
```

### Scoring

```
Score = 0.30·Similarity + 0.20·Budget + 0.15·Rating
      + 0.15·Sentiment  + 0.10·Location + 0.10·Facilities
```

| Factor | Meaning |
|---|---|
| Similarity | Cosine similarity between the TF-IDF vectors of the query and the business text |
| Budget | How well the price range fits the requested budget |
| Rating | Bayesian average: `(v/(v+m))·R + (m/(v+m))·C`, with `m = 50` and `C` = catalogue mean |
| Sentiment | Average VADER compound score of the business's reviews, rescaled to 0 to 1 |
| Location | City/area match, or a distance score `exp(-d/6)` when a reference location is used |
| Facilities | Share of requested facilities the business offers |

When a reference location is active, the location weight rises to at least 0.25 and the other weights are scaled down so they still sum to 1.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python |
| UI | Streamlit, custom CSS, Plotly, Folium, streamlit-folium |
| Database | SQLite, SQLAlchemy 2.0 |
| NLP / ML | NLTK, scikit-learn (TF-IDF, cosine similarity), VADER |
| Data | pandas, NumPy, openpyxl |
| Security / config | bcrypt, python-dotenv |
| Testing | pytest |

## Project structure

```
app.py                  Entry point: login gate and search studio
config.py               Settings, weights, categories, cities
pages/                  Dashboard, Discover, Recommendations, Compare,
                        Favourites, Search History, Admin Dashboard
modules/                authentication, query_processor, search_engine,
                        recommendation_engine, sentiment_analysis,
                        explanation_engine, comparison, personalization
utils/                  helpers, location_utils, preprocessing, validation
database/               db.py, models.py, seed_data.py
data/                   businesses.csv, reviews.csv, generate_dataset.py
tests/                  Unit tests
evaluate.py             Offline evaluation script
setup_nltk.py           Downloads required NLTK data
run_app.bat             One-click launcher for Windows
```

## Setup

**Requirements:** Python 3.10 or newer (developed on 3.13) and Git.

```bash
# 1. Clone
git clone https://github.com/yagnashreebshoney-cell/Local-business-recommendation.git
cd Local-business-recommendation

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data (once)
python setup_nltk.py

# 5. Create your environment file
copy .env.example .env         # Windows
# cp .env.example .env         # macOS / Linux
```

Open `.env` and **change `SECRET_KEY` and `ADMIN_PASSWORD`** before running the app.

## Run

```bash
streamlit run app.py
```

Open <http://localhost:8501>. On the first start the app creates the database and loads the businesses and reviews from `data/*.csv`, which takes about a minute because every review is analysed for sentiment. Register an account on the first screen to begin. The admin account is created from the values in `.env`.

On Windows you can also double-click `run_app.bat`.

## Dataset

The sample dataset has **764 businesses and 3,650 reviews** across **8 cities** (Bangalore, Mumbai, Delhi, Hyderabad, Chennai, Kolkata, Pune, Jaipur) and **11 categories** (Restaurants, Cafes, Gyms, Hotels, Salons, Hospitals, Pharmacies, Supermarkets, Electronics, Bakeries, Opticals), with 8 businesses per category in each city.

> **Please note:** this is demonstration data.
> - City and locality names and approximate locality coordinates are real.
> - Some business names and coordinates were imported from OpenStreetMap.
> - The remaining listings are generated by `data/generate_dataset.py`.
> - **Ratings, review counts, prices, facilities and review texts are simulated.**
>
> Results therefore show how the ranking logic behaves, not real customer opinion.

Map data © OpenStreetMap contributors (ODbL).

## Evaluation

`evaluate.py` runs 20 test queries with hand-written expected criteria. Relevance is graded from the database (2 = meets every criterion, 1 = right category and city only, 0 = otherwise), and four rankers are compared.

| System | Precision@5 | NDCG@5 | MRR |
|---|---|---|---|
| Random | 0.009 | 0.010 | 0.041 |
| Top-Rated | 0.010 | 0.021 | 0.074 |
| TF-IDF Only | 0.740 | 0.879 | 0.867 |
| **LocalLens Hybrid** | **0.800** | **0.933** | **0.933** |

Query parsing accuracy: category 20/20, city 20/20.

**Read these numbers carefully.** The labels use criteria (budget, facilities, rating) that the hybrid score also uses, there are only 20 queries, and the data is partly synthetic. Treat the result as a pilot, and compare Hybrid against TF-IDF rather than against the near-zero baselines.

To reproduce:

```bash
python evaluate.py
```

Outputs are written to `data/evaluation_results.csv`, `data/evaluation_per_query.csv` and `data/evaluation_chart.png`.

## Tests

```bash
pytest
```

## Screenshots

![Home page with search studio](docs/screenshots/home.png)

<!-- Add more screenshots to docs/screenshots/ and uncomment, for example:
![Best pick and comparison](docs/screenshots/best-pick.png)
![Map view](docs/screenshots/map.png)
-->

## Limitations

- Ratings, prices and reviews are simulated, and part of the business list is generated.
- Query parsing is rule-based and supports only the listed categories and cities. It does not handle typos or other languages.
- TF-IDF cannot match meaning, so "cheap eats" will not find "budget restaurant" unless the words appear in the data.
- VADER can misread sarcasm and mixed-language reviews.
- Weights are hand-set and have not been tuned on real feedback.
- Distance is straight-line, not travel time.

## Future work

- Real listings and ratings from a places API
- Sentence-embedding search combined with TF-IDF
- Collaborative filtering and learned weights
- Aspect-based sentiment (service, price, cleanliness)
- User-adjustable priority sliders
- Typo-tolerant and multilingual search (Hindi, Hinglish)
- Travel-time routing and deployment with PostgreSQL

## Author

**Yagnashree**, B.Tech AI & Data Science, CMRIT, Bangalore
Guide: Apoorva G
