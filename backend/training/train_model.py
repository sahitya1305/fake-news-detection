import pandas as pd
import pickle
import pathlib
import sys

# Add project root to path
sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent.parent))

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from backend.utils.preprocess import clean_text

import sys
import codecs

# Set default output encoding to UTF-8 to prevent console printing issues on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# -----------------------------------
# PATHS
# -----------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = BASE_DIR / "model"

# -----------------------------------
# LOAD DATASET
# -----------------------------------
try:
    data = pd.read_csv(DATASET_DIR / "WELFake_Dataset.csv")
    print("[SUCCESS] Dataset loaded successfully")

except FileNotFoundError as e:
    print(f"[ERROR] Dataset not found: {e}")
    exit(1)

# -----------------------------------
# CLEAN DATA & DATA AUGMENTATION
# -----------------------------------
# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

data['title'] = data['title'].fillna('')
data['text'] = data['text'].fillna('')

print("[CLEANING] Cleaning data and preparing samples...")

# To make the model robust to both long articles and short headlines,
# we construct the training set with:
# 1. Full articles (Title + Text)
# 2. Headlines alone (Title) for valid, sufficiently long titles

combined_content = (data['title'] + " " + data['text']).apply(clean_text)
titles_only = data['title'].apply(clean_text)

# Select valid title samples (non-empty and longer than 5 chars after cleaning)
valid_title_mask = titles_only.str.strip().str.len() > 5
titles_only_valid = titles_only[valid_title_mask]
labels_titles_valid = data['label'][valid_title_mask]

# Combine both sets
X = pd.concat([combined_content, titles_only_valid], ignore_index=True)
y = pd.concat([data['label'], labels_titles_valid], ignore_index=True)

print(f"[INFO] Training dataset augmented: {len(data)} original rows -> {len(X)} sample rows")
print("\n[INFO] Label Distribution:")
print(y.value_counts())

# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------------
# TF-IDF
# -----------------------------------
vectorizer = TfidfVectorizer(
    max_features=25000,
    ngram_range=(1, 2),
    stop_words='english',
    min_df=2,
    max_df=0.85,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("[SUCCESS] Text vectorization complete")

# -----------------------------------
# MODEL
# -----------------------------------
model = LogisticRegression(
    C=2.0,
    class_weight='balanced',
    max_iter=1000,
    random_state=42
)

print("[TRAINING] Training model...")

model.fit(X_train_vec, y_train)

print("[SUCCESS] Model training completed")

# -----------------------------------
# PREDICTIONS
# -----------------------------------
y_pred = model.predict(X_test_vec)

# -----------------------------------
# EVALUATION
# -----------------------------------
print("\n[INFO] MODEL PERFORMANCE\n")

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\n[INFO] Classification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------------
# SAVE MODEL
# -----------------------------------
MODEL_DIR.mkdir(exist_ok=True)

with open(MODEL_DIR / "fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open(MODEL_DIR / "vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n[SUCCESS] Model and vectorizer saved successfully!")