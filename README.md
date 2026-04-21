# 🛡️ Near-Miss Accident Prediction System
### Using Data Mining Techniques · ML Dashboard

---

## 📌 Project Description

A production-style Machine Learning system that predicts **near-miss accident risk** in real time using three data mining classifiers. It takes vehicle sensor inputs (speed, distance to obstacle, acceleration) and outputs a **Safe / Risk** prediction with confidence scores and an automatic safe-speed recommendation.

Built with a premium dark-themed **Streamlit** dashboard that looks and feels like a real smart driving assistant.

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train models (optional — runs automatically on first launch)
```bash
python model.py
```

### 3. Launch the Streamlit UI
```bash
streamlit run app.py
```

The browser will open at `http://localhost:8501`

---

## ✨ Features

| Feature | Detail |
|---|---|
| **ML Models** | Decision Tree, KNN, Naive Bayes |
| **Auto Model Selection** | Picks best model by F1-Score + 5-fold CV |
| **Real-Time Prediction** | Instant Safe / Risk verdict with probability |
| **Safe Speed Advisor** | Auto-calculates safe speed when risk detected |
| **Premium Dark UI** | Futuristic dashboard with animated status cards |
| **Interactive Gauge** | Plotly risk-probability gauge chart |
| **Model Comparison** | Bar chart + metric table across all 3 models |
| **Dataset Visualizer** | Scatter plot of Speed vs Distance colored by label |
| **One-Click Retrain** | Sidebar button to regenerate dataset and retrain |

---

## 🤖 Model Explanation

### Decision Tree Classifier
- Builds a tree of if-then rules from training data
- Highly interpretable; good with non-linear boundaries
- `max_depth=6` prevents overfitting

### K-Nearest Neighbors (KNN)
- Classifies based on majority vote of 7 nearest training examples
- Uses Euclidean distance in scaled feature space
- Excellent at capturing local patterns

### Naive Bayes (GaussianNB)
- Probabilistic classifier using Bayes' theorem
- Assumes feature independence (Gaussian distribution)
- Fast and strong baseline; provides natural probability outputs

### Model Selection
All three models are trained and evaluated on:
- Accuracy, Precision, Recall, F1-Score (test set)
- 5-fold Cross-Validated F1 (entire dataset)

The model with the **highest F1-Score** on the test set is automatically selected and saved as `model.pkl`.

---

## 📁 File Structure

```
near_miss_prediction/
 ├── app.py              ← Streamlit premium UI
 ├── model.py            ← Training, evaluation & prediction logic
 ├── dataset.py          ← Synthetic data generation
 ├── data.csv            ← Generated dataset (500 rows)
 ├── model.pkl           ← Best trained classifier (auto-generated)
 ├── scaler.pkl          ← Feature scaler (auto-generated)
 ├── model_report.json   ← Comparison metrics (auto-generated)
 ├── requirements.txt    ← Python dependencies
 └── README.md           ← This file
```

---

## 📊 Dataset

500 synthetic rows generated with physics-based logic:

| Column | Type | Description |
|---|---|---|
| `distance` | float | Distance to nearest obstacle (metres) |
| `speed` | float | Vehicle speed (km/h) |
| `acceleration` | float | Current acceleration (m/s², negative = braking) |
| `label` | int | 0 = Safe, 1 = Near-Miss Risk |

**Risk logic:**
- High speed + short distance → Risk
- Sudden heavy acceleration at close range → Risk
- Adequate distance + gentle driving → Safe

---

## 🔧 Safe Speed Algorithm

When risk is detected, the system recommends a safe speed using stopping-distance physics:

```
safe_stopping_dist = speed² / (2 × deceleration)
safe_speed = √(2 × deceleration × current_distance)
```

Capped at 75% of current speed for extra safety margin, minimum 5 km/h.

---

## 📦 Dependencies

- `streamlit` — UI framework
- `pandas` — data handling
- `numpy` — numerical computation
- `scikit-learn` — ML models
- `plotly` — interactive charts

---

*Built as a Data Mining academic project demonstrating real-world ML pipeline design.*
