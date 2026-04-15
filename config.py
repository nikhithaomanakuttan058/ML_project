"""
Configuration and constants for the Multilingual Language Identification System.
"""
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ─── API Keys ────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model", "saved")
MODEL_PATH = os.path.join(MODEL_DIR, "language_model.joblib")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")

# ─── Supported file extensions ───────────────────────────────────────────────
SUPPORTED_TEXT_EXTENSIONS = [".txt", ".pdf"]
SUPPORTED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".m4a", ".flac", ".ogg"]

# ─── Language metadata ───────────────────────────────────────────────────────
# Maps language name (as in dataset) → ISO 639-1 code, script, and region
LANGUAGE_INFO = {
    "Arabic":     {"iso": "ar", "script": "Arabic",      "region": "Middle East & North Africa"},
    "Chinese":    {"iso": "zh", "script": "Han (Simplified/Traditional)", "region": "East Asia"},
    "Dutch":      {"iso": "nl", "script": "Latin",       "region": "Western Europe"},
    "English":    {"iso": "en", "script": "Latin",       "region": "Global"},
    "Estonian":   {"iso": "et", "script": "Latin",       "region": "Northern Europe"},
    "French":     {"iso": "fr", "script": "Latin",       "region": "Western Europe & Africa"},
    "Hindi":      {"iso": "hi", "script": "Devanagari",  "region": "South Asia"},
    "Indonesian": {"iso": "id", "script": "Latin",       "region": "Southeast Asia"},
    "Japanese":   {"iso": "ja", "script": "Kanji / Hiragana / Katakana", "region": "East Asia"},
    "Korean":     {"iso": "ko", "script": "Hangul",      "region": "East Asia"},
    "Latin":      {"iso": "la", "script": "Latin",       "region": "Historical (Europe)"},
    "Persian":    {"iso": "fa", "script": "Arabic (Perso-Arabic)", "region": "Middle East & Central Asia"},
    "Portugese":  {"iso": "pt", "script": "Latin",       "region": "Southern Europe & South America"},
    "Pushto":     {"iso": "ps", "script": "Arabic (Pashto)", "region": "South & Central Asia"},
    "Romanian":   {"iso": "ro", "script": "Latin",       "region": "Eastern Europe"},
    "Russian":    {"iso": "ru", "script": "Cyrillic",    "region": "Eastern Europe & Northern Asia"},
    "Spanish":    {"iso": "es", "script": "Latin",       "region": "Europe & Latin America"},
    "Swedish":    {"iso": "sv", "script": "Latin",       "region": "Northern Europe"},
    "Tamil":      {"iso": "ta", "script": "Tamil",       "region": "South Asia & Southeast Asia"},
    "Thai":       {"iso": "th", "script": "Thai",        "region": "Southeast Asia"},
    "Turkish":    {"iso": "tr", "script": "Latin",       "region": "Western Asia & Southeastern Europe"},
    "Urdu":       {"iso": "ur", "script": "Nastaliq (Arabic)", "region": "South Asia"},
}

# ─── Model hyper-params ──────────────────────────────────────────────────────
TFIDF_PARAMS = {
    "analyzer": "char_wb",
    "ngram_range": (2, 4),
    "max_features": 50000,
    "sublinear_tf": True,
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
