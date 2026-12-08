# LocalLens — AI-Powered Local Business Discovery & Recommendation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![SQLite](https://img.shields.io/badge/Database-SQLite-green?style=flat-square&logo=sqlite)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

**An intelligent platform for discovering local businesses using NLP, TF-IDF, and hybrid AI recommendations.**

*BTech Artificial Intelligence & Data Science — Major Project*

</div>

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Live Demo Features](#live-demo-features)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [AI/ML Implementation Details](#aiml-implementation-details)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the Application](#running-the-application)
- [Default Credentials](#default-credentials)
- [Module Documentation](#module-documentation)
- [Evaluation Metrics](#evaluation-metrics)
- [API & Data Models](#api--data-models)
- [Running Tests](#running-tests)
- [GitHub Setup](#github-setup)
- [Viva Explanation Points](#viva-explanation-points)

---

## 🎯 Project Overview

LocalLens is a full-stack AI-powered web application that helps users discover and get personalized recommendations for local businesses in Indian cities. 

**Problem Statement:** Existing business listing apps (like Zomato, JustDial) show results based on simple keyword matching. LocalLens understands the user's natural language query to extract intent, budget, location, and facilities, then uses a hybrid ML recommendation engine to rank businesses intelligently.

**Key Innovation:**
- Natural language query understanding (no rigid form-filling)
- Hybrid recommendation (TF-IDF Content Filtering + Multi-factor Weighted Scoring)
- Explainable AI — every recommendation comes with a human-readable reason
- Real-time VADER sentiment analysis on customer reviews
- Dynamic database that admins can extend with new businesses

---

## ✨ Live Demo Features

| Feature | Description |
|---------|-------------|
| 🧠 **AI Recommendations** | Hybrid TF-IDF + Weighted Scoring engine |
| 💬 **Natural Language Search** | "Affordable cafes in Bangalore with Wi-Fi" |
| 😊 **Sentiment Analysis** | VADER analyzes all customer reviews |
| 🗺️ **Interactive Maps** | Folium + OpenStreetMap business locations |
| ⚖️ **Business Comparison** | Radar charts, side-by-side metrics |
| 🔐 **Authentication** | Register, login, admin roles |
| 🛡️ **Admin Dashboard** | Add/edit/delete businesses, CSV import |
| ❤️ **Favourites** | Save businesses, track preferences |
| 📋 **Search History** | Browse and re-run past searches |
| 📊 **Analytics Dashboard** | Business and review statistics |

---

## 🏗️ Architecture

```
User Query (Natural Language)
        │
        ▼
┌─────────────────────┐
│   Query Processor   │  ← NLTK keyword extraction
│   (NLP Parsing)     │    Category, City, Budget, Facilities
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐    ┌──────────────────────┐
│ Recommendation      │◄───│   SQLite Database     │
│ Engine (TF-IDF +    │    │   Business Records    │
│ Weighted Scoring)   │    └──────────────────────┘
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Sentiment Analysis  │  ← VADER on customer reviews
│ (VADER)             │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Explanation Engine  │  ← Why was this recommended?
└─────────┬───────────┘
          │
          ▼
   Ranked Results (Top 10)
   with Explanations & Scores
```

### Recommendation Score Formula

```
Final Score = (Similarity × 0.30) + (Budget × 0.20) + 
              (Rating × 0.15)    + (Sentiment × 0.15) + 
              (Location × 0.10)  + (Facilities × 0.10)
```

---

## 🛠️ Technology Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Frontend** | Streamlit 1.32+ | Web UI framework |
| **Styling** | Custom CSS (Glassmorphism) | Premium dark theme |
| **Backend** | Python 3.10+ | Application logic |
| **NLP** | NLTK + Regex | Query parsing & keyword extraction |
| **Sentiment** | VADER (vaderSentiment) | Review sentiment scoring |
| **ML** | Scikit-learn TF-IDF | Text vectorization |
| **Similarity** | Cosine Similarity | Business-query matching |
| **Database** | SQLite + SQLAlchemy ORM | Persistent storage |
| **Visualization** | Plotly + Matplotlib | Interactive charts |
| **Maps** | Folium + OpenStreetMap | Business location maps |
| **Auth** | bcrypt | Secure password hashing |
| **Testing** | pytest | Unit test suite |

All technologies are **free and open-source**.

---

## 🤖 AI/ML Implementation Details

### 1. Natural Language Processing (Query Processor)

**What it does:** Converts "Find affordable cafes in Bangalore with Wi-Fi under ₹500" into structured filters.

**Technique:** Rule-based NLP with:
- Keyword dictionary matching for category detection
- Regex patterns for budget extraction (`under ₹500`, `below 1000`)
- City alias mapping (`Bengaluru → Bangalore`)
- Facility keyword matching
- Confidence scoring (0.0 to 1.0)

**Why not LLMs?** LLMs require paid APIs and internet access. Our rule-based approach works offline, is fully interpretable, and achieves >90% accuracy on typical Indian business queries.

### 2. TF-IDF Vectorization (Recommendation Engine)

**What is TF-IDF?**
- **TF (Term Frequency):** How often a word appears in a document
- **IDF (Inverse Document Frequency):** How rare the word is across all documents
- **TF-IDF = TF × IDF** → Words unique to a business get high scores

**How we use it:**
1. Each business is converted to a text "document" (category + description + facilities + city)
2. All documents are vectorized into a matrix using `TfidfVectorizer`
3. The user's query becomes another vector
4. Cosine Similarity measures the angle between query and business vectors
5. cos(θ) = 1 means perfectly similar, cos(θ) = 0 means no similarity

### 3. Cosine Similarity

```python
cosine_similarity = (A · B) / (|A| × |B|)
```

Businesses most similar in direction (not magnitude) to the query rank highest.

### 4. Hybrid Scoring

We combine 6 independent signals, each normalized to [0, 1]:

| Signal | Computation |
|--------|------------|
| **Similarity** | TF-IDF cosine similarity of query vs. business document |
| **Budget** | 1 - (price_min / budget_max) if within budget |
| **Rating** | business.rating / 5.0 |
| **Sentiment** | (VADER compound + 1) / 2 |
| **Location** | 1.0 if city matches + 0.2 bonus for area match |
| **Facilities** | matched_facilities / requested_facilities |

### 5. VADER Sentiment Analysis

**VADER** (Valence Aware Dictionary and sEntiment Reasoner):
- Designed for short social media texts and reviews
- Understands capitalization ("GREAT" vs "great"), punctuation ("!!!")
- Handles negation ("not bad" = somewhat positive)
- Output: compound score [-1, +1]
  - compound ≥ 0.05 → Positive
  - compound ≤ -0.05 → Negative
  - else → Neutral

### 6. Evaluation Metrics

| Metric | Formula | What it Measures |
|--------|---------|----------------|
| **Precision@K** | Relevant in top-K / K | How precise are top-K results? |
| **Recall@K** | Relevant in top-K / Total relevant | How many relevant items found? |
| **NDCG@K** | DCG / Ideal DCG | Ranking quality (higher ranks = more reward) |
| **Coverage** | Unique recommended / Total businesses | Catalog diversity |

---

## 📁 Project Structure

```
local-business-recommender/
│
├── app.py                        # Main Streamlit entry point & landing page
├── config.py                     # App configuration, weights, constants
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore                    # Git ignore rules
├── .env.example                  # Environment variable template
│
├── data/
│   ├── businesses.csv            # 60 seed businesses across 8 Indian cities
│   ├── reviews.csv               # 150 seed customer reviews
│   └── local_business.db        # SQLite database (auto-created, gitignored)
│
├── database/
│   ├── __init__.py
│   ├── db.py                     # SQLAlchemy engine, session, init_db, backup
│   ├── models.py                 # ORM models: User, Business, Review, etc.
│   └── seed_data.py              # Populates DB from CSV on first run
│
├── modules/
│   ├── __init__.py
│   ├── authentication.py         # Register, login, bcrypt, session state
│   ├── business_manager.py       # CRUD operations, CSV import/export
│   ├── search_engine.py          # NL search pipeline, search history
│   ├── recommendation_engine.py  # TF-IDF + Hybrid Weighted Scorer
│   ├── sentiment_analysis.py     # VADER review sentiment
│   ├── query_processor.py        # NLP entity extraction from queries
│   ├── explanation_engine.py     # Why-recommended explainer
│   ├── comparison.py             # Side-by-side business comparison
│   └── personalization.py        # Favourites, preferences, feedback
│
├── pages/
│   ├── 1_Dashboard.py            # Analytics overview
│   ├── 2_Discover_Businesses.py  # Browse & filter businesses
│   ├── 3_Recommendations.py      # AI recommendation interface (main feature)
│   ├── 4_Compare_Businesses.py   # Side-by-side comparison
│   ├── 5_Favourites.py           # Saved businesses & user preferences
│   ├── 6_Search_History.py       # Past searches & trends
│   └── 7_Admin_Dashboard.py      # Admin management interface
│
├── utils/
│   ├── preprocessing.py          # Text cleaning, TF-IDF feature engineering
│   ├── validation.py             # Input validation functions
│   ├── helpers.py                # Streamlit UI helpers, chart functions
│   └── location_utils.py         # Haversine distance, Folium maps
│
├── assets/
│   └── style.css                 # Custom dark theme CSS
│
└── tests/
    ├── test_database.py          # DB models, CRUD, seeding tests
    ├── test_search.py            # NLP parsing, preprocessing, validation
    ├── test_recommendation.py    # ML engine, metrics, scoring
    └── test_sentiment.py         # VADER analysis, explanation engine
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10 or newer
- pip (Python package manager)
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/local-business-recommender.git
cd local-business-recommender
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('vader_lexicon')"
```

### Step 5: (Optional) Environment Variables

```bash
cp .env.example .env
# Edit .env with your preferences
```

---

## 🚀 Running the Application

```bash
streamlit run app.py
```

The app will open at: **http://localhost:8501**

On first run, the app automatically:
1. Creates the SQLite database
2. Seeds 60 businesses and 150 reviews from CSV
3. Creates the default admin account

---

## 🔐 Default Credentials

| Role | Username | Password |
|------|----------|----------|
| **Admin** | `admin` | `admin123` |
| **Guest** | (no login needed) | — |

> ⚠️ Change the admin password after your first login in a production environment.

---

## 📖 Module Documentation

### `modules/query_processor.py`
Extracts structured fields from natural language queries using keyword dictionaries and regex.

**Key class:** `QueryProcessor`
**Key method:** `process(query: str) → ParsedQuery`

### `modules/recommendation_engine.py`
Hybrid recommendation system combining TF-IDF cosine similarity with multi-factor weighted scoring.

**Key class:** `RecommendationEngine`
**Key methods:** `fit(businesses)`, `recommend(parsed_query, top_n) → List[Dict]`

### `modules/sentiment_analysis.py`
VADER-based review sentiment analysis.

**Key functions:** `analyze_single_review(text)`, `analyze_business_reviews(reviews)`

### `modules/explanation_engine.py`
Generates human-readable explanations for each recommendation.

**Key functions:** `generate_explanation(business, parsed_query)`, `generate_batch_explanations(businesses, parsed_query)`

---

## 📊 Evaluation Metrics

The recommendation engine is evaluated using information retrieval metrics:

```python
# Example usage in the app:
engine = RecommendationEngine()
p_at_5 = engine.compute_precision_at_k(recommended_ids, relevant_ids, k=5)
r_at_5 = engine.compute_recall_at_k(recommended_ids, relevant_ids, k=5)
ndcg    = engine.compute_ndcg_at_k(recommended_ids, relevant_ids, k=5)
coverage = engine.compute_coverage(all_recommendation_lists, total_businesses)
```

---

## 🗄️ API & Data Models

### Business Model
```python
Business(
    id, name, category, city, area, address,
    latitude, longitude, rating, review_count,
    price_range, price_min, price_max,
    facilities,  # comma-separated: "Wi-Fi, Parking, AC"
    services, opening_hours, description,
    is_active, created_at, updated_at
)
```

### Review Model
```python
Review(
    id, business_id, user_id, reviewer_name,
    rating, review_text,
    sentiment_label,  # positive / neutral / negative
    sentiment_score,  # VADER compound: -1 to +1
    created_at
)
```

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_recommendation.py -v

# Run with coverage report
pytest tests/ --cov=modules --cov=utils --cov-report=term-missing
```

---

## 📡 GitHub Setup

### Initialize and Push to GitHub

```bash
# 1. Initialize git repository
git init

# 2. Add all files
git add .

# 3. First commit
git commit -m "Initial commit: LocalLens AI Business Recommendation System"

# 4. Create a new repo on github.com, then:
git remote add origin https://github.com/YOUR_USERNAME/local-business-recommender.git
git branch -M main
git push -u origin main
```

### What's in .gitignore
- `data/*.db` — SQLite database (re-created from CSV on first run)
- `.env` — Secrets and credentials
- `venv/`, `.venv/` — Virtual environment
- `__pycache__/` — Compiled Python files
- `*.pyc` — Bytecode files

---

## 🎓 Viva Explanation Points

### Q: Why TF-IDF and not word embeddings (Word2Vec/BERT)?

TF-IDF is **interpretable** — you can explain why a word contributed to the similarity score. Word embeddings are "black boxes" for this use case. TF-IDF also works with zero training data (no model training needed), which is ideal for a dynamic database where new businesses are added frequently.

### Q: Why VADER for sentiment and not a deep learning model?

VADER is specifically designed for **short social media text** (like business reviews). It:
- Works without training data
- Understands slang, capitalization, punctuation amplifiers
- Is deterministic and interpretable
- Runs in milliseconds per review

A BERT-based sentiment model would require GPUs and training data to outperform VADER on this domain.

### Q: What is Cosine Similarity and why is it used?

Cosine similarity measures the **angle** between two vectors, not their magnitude. This is ideal for text similarity because two documents about "affordable cafes with Wi-Fi" should be similar regardless of document length. It maps the relationship between high-dimensional TF-IDF vectors to a single [0, 1] score.

### Q: How does the hybrid approach improve recommendations over pure TF-IDF?

Pure TF-IDF only considers text similarity. A business might perfectly match your query keywords but have terrible reviews and be over your budget. The hybrid approach combines:
- **Text similarity** (does it match what you asked for?)
- **Budget compatibility** (can you afford it?)
- **Rating quality** (is it well-rated?)
- **Sentiment** (do customers like it?)
- **Location** (is it where you want it?)
- **Facilities** (does it have what you need?)

This produces recommendations that satisfy all user requirements, not just keyword matching.

### Q: How is the recommendation score calculated?

```
Score = Σ(weight_i × normalized_score_i) × 100

Where:
- Similarity score = cosine_similarity(query_vector, business_vector)
- Budget score     = max(0, 1 - price_min/budget_max)
- Rating score     = rating / 5.0
- Sentiment score  = (vader_compound + 1) / 2
- Location score   = 1.0 if city matches + 0.2 if area matches
- Facility score   = matched_facilities / requested_facilities
```

---

## 📄 License

MIT License — Free for educational and personal use.

---

<div align="center">

**Built with ❤️ for BTech AI & DS Project**

*LocalLens v1.0 — AI-Powered Local Business Discovery*

</div>
