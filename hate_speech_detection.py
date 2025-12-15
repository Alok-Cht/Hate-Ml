# hate_speech_detection.py

import pandas as pd
import numpy as np
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import joblib

# -----------------------------
# 1. Download NLTK resources
# -----------------------------
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# -----------------------------
# 2. Load dataset
# -----------------------------
df = pd.read_csv("labeled_data.csv", encoding='latin-1')  # update file path if needed
df = df[['tweet', 'class']].copy()
df = df.rename(columns={'tweet': 'text', 'class': 'label'})

print("Loaded dataset with shape:", df.shape)
print(df['label'].value_counts())

# -----------------------------
# 3. Text cleaning function
# -----------------------------
def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'http\S+|www.\S+', '', text)  # remove URLs
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = text.strip()
    return text

df['text_clean'] = df['text'].apply(clean_text)

# -----------------------------
# 4. Preprocessing: stopwords + lemmatization
# -----------------------------
def preprocess(text):
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

df['text_clean'] = df['text_clean'].apply(preprocess)

# -----------------------------
# 5. Encode labels
# -----------------------------
le = LabelEncoder()
df['label_enc'] = le.fit_transform(df['label'])
print("Label encoder mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# -----------------------------
# 6. Train/Test split
# -----------------------------
X = df['text_clean']
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train set:", X_train.shape, "Test set:", X_test.shape)

# -----------------------------
# 7. Vectorize text using TF-IDF
# -----------------------------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -----------------------------
# 8. Train models and evaluate
# -----------------------------
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(kernel='linear', probability=True, random_state=42)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_tfidf, y_train)
    y_pred = model.predict(X_test_tfidf)
    y_proba = None
    try:
        y_proba = model.predict_proba(X_test_tfidf)
    except:
        pass

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    cls_report = classification_report(y_test, y_pred, zero_division=0)

    roc_auc = None
    if y_proba is not None and y_proba.shape[1] > 1:
        roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')

    results[name] = {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'confusion_matrix': cm,
        'classification_report': cls_report,
        'roc_auc': roc_auc
    }

    print(f"Results for {name}:")
    print("Accuracy:", acc)
    print("Precision (weighted):", prec)
    print("Recall (weighted):", rec)
    print("F1-score (weighted):", f1)
    print("Confusion Matrix:\n", cm)
    if roc_auc:
        print("ROC-AUC (OVR):", roc_auc)
    print("Classification Report:\n", cls_report)

# -----------------------------
# 9. Hyperparameter tuning for RandomForest
# -----------------------------
print("\n--- Hyperparameter Tuning: RandomForest ---")
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5]
}

grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring='f1_weighted',
    verbose=1,
    n_jobs=-1
)
grid.fit(X_train_tfidf, y_train)

print("Best params:", grid.best_params_)
best_rf = grid.best_estimator_

# Evaluate tuned model
y_pred = best_rf.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
print("Tuned RandomForest — Accuracy:", acc, "F1-score:", f1)

# -----------------------------
# 10. Save model and vectorizer
# -----------------------------
joblib.dump(best_rf, 'hate_speech_rf_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("Model and vectorizer saved.")
