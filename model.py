"""
model.py - Model Training, Evaluation & Selection
Near-Miss Accident Prediction System
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from dataset import generate_dataset


FEATURES = ["distance", "speed", "acceleration"]
TARGET   = "label"

MODEL_PATH    = "model.pkl"
SCALER_PATH   = "scaler.pkl"
REPORT_PATH   = "model_report.json"
DATA_PATH     = "data.csv"


def load_or_generate_data(path=DATA_PATH):
    if not os.path.exists(path):
        print("[model.py] data.csv not found — generating...")
        generate_dataset(output_path=path)
    df = pd.read_csv(path)
    print(f"[model.py] Loaded dataset: {len(df)} rows")
    return df


def train_and_evaluate():
    df = load_or_generate_data()

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features (important for KNN; harmless for others)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "KNN":           KNeighborsClassifier(n_neighbors=7, metric="euclidean"),
        "Naive Bayes":   GaussianNB(),
    }

    results = {}
    trained_models = {}

    print("\n" + "="*60)
    print("  MODEL TRAINING & EVALUATION REPORT")
    print("="*60)

    for name, clf in models.items():
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        cv   = cross_val_score(clf, scaler.transform(X), y, cv=5, scoring="f1").mean()

        results[name] = {
            "accuracy":  round(acc,  4),
            "precision": round(prec, 4),
            "recall":    round(rec,  4),
            "f1_score":  round(f1,   4),
            "cv_f1":     round(cv,   4),
        }
        trained_models[name] = clf

        cm = confusion_matrix(y_test, y_pred)
        print(f"\n▶ {name}")
        print(f"   Accuracy : {acc:.4f}   Precision: {prec:.4f}")
        print(f"   Recall   : {rec:.4f}   F1-Score : {f1:.4f}   CV-F1: {cv:.4f}")
        print(f"   Confusion Matrix:\n{cm}")

    # Select best model by F1-score
    best_name = max(results, key=lambda k: results[k]["f1_score"])
    best_clf  = trained_models[best_name]

    print("\n" + "="*60)
    print(f"  BEST MODEL: {best_name}  (F1={results[best_name]['f1_score']:.4f})")
    print("="*60 + "\n")

    # Save best model + scaler
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_clf, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    # Save full report for UI
    report = {
        "best_model":   best_name,
        "all_results":  results,
        "features":     FEATURES,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[model.py] Saved → {MODEL_PATH}, {SCALER_PATH}, {REPORT_PATH}")
    return best_clf, scaler, results, best_name


def load_model():
    """Load saved model and scaler."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("[model.py] Saved model not found — training now...")
        train_and_evaluate()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


def predict(distance: float, speed: float, acceleration: float):
    """
    Returns:
        label (0/1), probability (float), safe_speed (float or None)
    """
    model, scaler = load_model()
    x = np.array([[distance, speed, acceleration]])
    x_s = scaler.transform(x)

    label = int(model.predict(x_s)[0])

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_s)[0]
        confidence = float(proba[label])
        risk_prob  = float(proba[1])
    else:
        confidence = 1.0
        risk_prob  = float(label)

    safe_speed = None
    if label == 1:
        # Heuristic: suggest speed so that stopping distance < current distance
        # Basic physics: stopping_dist ≈ speed² / (2 * decel)  (decel ≈ 7 m/s²)
        decel = 7.0
        max_safe_speed = float(np.sqrt(max(2 * decel * distance, 0)))
        max_safe_speed = round(min(max_safe_speed, speed * 0.75), 1)
        safe_speed = max(5.0, max_safe_speed)

    return label, confidence, risk_prob, safe_speed


if __name__ == "__main__":
    train_and_evaluate()
    # Quick test
    print("\n--- Quick Predict Test ---")
    for d, s, a in [(100, 30, 0.5), (5, 90, 3.0), (20, 50, 1.0)]:
        lbl, conf, rp, ss = predict(d, s, a)
        status = "RISK" if lbl else "SAFE"
        print(f"  d={d:5.1f}  s={s:5.1f}  a={a:4.1f}  →  {status}  conf={conf:.2%}  risk_prob={rp:.2%}  safe_speed={ss}")
