"""
setup_nltk.py - Download required NLTK data packages
Run this ONCE after installing requirements.
Usage: python setup_nltk.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NLTK_DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")
os.makedirs(NLTK_DATA_PATH, exist_ok=True)

import nltk
nltk.data.path.insert(0, NLTK_DATA_PATH)

packages = {
    "punkt":        "tokenizers/punkt",
    "punkt_tab":    "tokenizers/punkt_tab",
    "stopwords":    "corpora/stopwords",
    "wordnet":      "corpora/wordnet",
    "vader_lexicon":"sentiment/vader_lexicon",
}

print(f"Downloading NLTK data to: {NLTK_DATA_PATH}\n")
for pkg, path in packages.items():
    try:
        nltk.data.find(path)
        print(f"  ✅ {pkg} already downloaded")
    except LookupError:
        print(f"  ⬇️  Downloading {pkg}...")
        nltk.download(pkg, download_dir=NLTK_DATA_PATH, quiet=False)
        print(f"  ✅ {pkg} downloaded")

print("\n✅ All NLTK data ready. You can now run: streamlit run app.py")
