"""
Train and evaluate the language identification model.

Usage:
    python -m model.train          (from project root)
    python model/train.py          (from project root)
"""
import os
import sys

# Ensure project root is on sys.path so `config` can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

from config import (
    DATASET_PATH, MODEL_DIR, MODEL_PATH,
    VECTORIZER_PATH, LABEL_ENCODER_PATH,
    TFIDF_PARAMS, TEST_SIZE, RANDOM_STATE,
)
from model.preprocessor import clean_text


def load_data() -> pd.DataFrame:
    """Load and clean the dataset."""
    print(f"📂 Loading dataset from {DATASET_PATH} ...")
    df = pd.read_csv(DATASET_PATH)
    print(f"   → {len(df):,} samples, {df['language'].nunique()} languages")

    # Drop nulls
    df.dropna(subset=["Text", "language"], inplace=True)

    # Preprocess text
    print("🧹 Cleaning text ...")
    df["clean_text"] = df["Text"].apply(clean_text)

    # Remove empty rows after cleaning
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    print(f"   → {len(df):,} samples after cleaning")
    return df


def train():
    """Full training pipeline."""
    df = load_data()

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(df["language"])

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"\n📊 Split → train: {len(X_train):,}  |  test: {len(X_test):,}")

    # TF-IDF vectorisation
    print("🔤 Fitting TF-IDF vectorizer ...")
    tfidf = TfidfVectorizer(**TFIDF_PARAMS)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    print(f"   → Vocabulary size: {len(tfidf.vocabulary_):,}")

    # Train model
    print("Training Multinomial Naive Bayes")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Test Accuracy: {acc:.4f}  ({acc*100:.2f}%)\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save artefacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(tfidf, VECTORIZER_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)
    print(f"💾 Model saved to  {MODEL_PATH}")
    print(f"💾 Vectorizer saved to  {VECTORIZER_PATH}")
    print(f"💾 LabelEncoder saved to  {LABEL_ENCODER_PATH}")


if __name__ == "__main__":
    train()
