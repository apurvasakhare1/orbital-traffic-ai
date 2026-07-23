# 🛰️ AI-Based Orbital Traffic Intelligence and Satellite Collision Risk Prediction

An end-to-end Artificial Intelligence system for monitoring orbital traffic, detecting satellite conjunctions, analysing orbital congestion, and predicting satellite collision risk using Machine Learning.

Developed as part of the **MSc Summer Research Project** in Data Science & Spatial Analytics.

---

# 📌 Project Overview

The increasing number of satellites in Low Earth Orbit (LEO) has significantly increased the probability of orbital conjunctions and potential collisions.

This project develops a complete AI-driven Orbital Traffic Intelligence platform that:

- Collects real satellite orbital data from CelesTrak
- Performs orbital preprocessing and feature engineering
- Detects conjunction events
- Analyses orbital congestion using the proposed Orbital Traffic Density Metric (OTDM)
- Detects congestion hotspots using DBSCAN clustering
- Predicts collision risk using Machine Learning
- Visualises results through an interactive Streamlit dashboard

---

# 🚀 Features

- Real satellite data from CelesTrak API
- SGP4 orbit propagation
- Orbital Traffic Density Metric (OTDM)
- DBSCAN hotspot detection
- Satellite conjunction detection
- KDTree nearest-neighbour search
- Machine Learning collision prediction
- SHAP explainability
- Interactive Streamlit Dashboard

---

# 🛰 Dataset

**Source**

- CelesTrak General Perturbations (GP) Catalogue

https://celestrak.org/

Dataset contains

- 15,637 active satellites
- Orbital parameters
- Mean Motion
- Inclination
- Eccentricity
- Epoch
- Bstar Drag
- RAAN
- Argument of Perigee
- Mean Anomaly

---

# ⚙ Methodology

The project consists of six stages.

## Stage 1 — Data Collection

- Download satellite orbital data from CelesTrak API
- Store JSON files locally

Outputs

- active_20260605.json
- active_20260607.json

---

## Stage 2 — Data Preprocessing

- Parse JSON data
- Remove duplicate satellites
- Remove stale TLE records
- Compute orbital altitude using Kepler's Third Law
- Store processed data in SQLite

Output

- orbital_traffic.db

---

## Stage 3 — Orbital Traffic Density Analysis

Novel contribution:

### Orbital Traffic Density Metric (OTDM)

\[
OTDM(s,i)=\frac{N(s,i)}{N_{total}}
\]

where

- N(s,i) = satellites inside one altitude shell and inclination band
- Ntotal = total satellites

Additional analysis

- DBSCAN clustering
- Orbital hotspot detection
- Congestion heatmaps

Outputs

- hotspot_clusters.csv
- dbscan_hotspots.png

---

## Stage 4 — Conjunction Assessment

Satellite positions propagated using

- SGP4

Nearest neighbour search performed using

- KDTree

Outputs

- Minimum miss distance
- Relative velocity
- Time of closest approach

Risk labels

High Risk

- Distance < 5 km

Medium Risk

- 5–25 km

Low Risk

- >25 km

Output

- conjunctions.csv

---

## Stage 5 — Machine Learning

Feature engineering

22 orbital features

Models evaluated

- Logistic Regression
- Random Forest
- Support Vector Machine
- XGBoost

Class imbalance handled using

- SMOTETomek

Validation

- Stratified 80:20 split
- 5-fold Cross Validation

---

## Stage 6 — Dashboard

Interactive Streamlit Dashboard

Modules

- Executive Overview
- Orbital Globe
- Traffic Density
- Collision Monitoring
- AI Risk Prediction
- Analytics
- Reports
- Settings

---

# 📊 Machine Learning Results

| Model | Accuracy | F1 Score |
|--------|----------|-----------|
| Logistic Regression | 98.38% | 98.74% |
| Support Vector Machine | 98.32% | 98.72% |
| XGBoost | 99.88% | 99.87% |
| **Random Forest** | **99.94%** | **99.94%** |

Best Model

✅ Random Forest

Performance

- Accuracy : 99.94%
- Precision : 99.94%
- Recall : 99.94%
- F1 Score : 99.94%
- Balanced Accuracy : 97.06%
- ROC-AUC : 1.00

---

# 📈 Generated Outputs

## Machine Learning

- Confusion Matrix
- ROC Curve
- Precision Recall Curve
- Feature Importance
- SHAP Summary
- Target Distribution
- Correlation Heatmap
- Model Comparison

## Orbital Analysis

- OTDM Heatmap
- DBSCAN Hotspots
- Conjunction Dataset

---

# 🧠 Technologies Used

Programming

- Python

Database

- SQLite

Libraries

- pandas
- NumPy
- scikit-learn
- XGBoost
- imbalanced-learn
- SHAP
- SGP4
- SciPy
- Plotly
- Matplotlib
- Streamlit

---

# 📂 Project Structure

```
orbital-traffic-ai
│
├── analytics/
├── dashboard/
├── database/
├── ml/
├── models/
├── outputs/
├── propagation/
├── tests/
├── requirements.txt
└── README.md
```

---

# ▶ Installation

Clone repository

```bash
git clone https://github.com/USERNAME/orbital-traffic-ai.git
```

Install requirements

```bash
pip install -r requirements.txt
```

Run dashboard

```bash
streamlit run dashboard/app.py
```

---

# 📌 Future Improvements

- Real-time CelesTrak updates
- Larger conjunction datasets
- Better High-Risk event prediction
- Temporal sequence learning using LSTM
- SHAP-based decision explanations
- Space-Track integration
- CesiumJS 3D orbital visualisation
- Operational Space Traffic Management deployment

---

# 👩‍💻 Author

**Apurva Nathrao Sakhare**

MSc Data Science & Spatial Analytics

Symbiosis Institute of Geoinformatics

Dual Degree Program

MS Artificial Intelligence, Machine Learning & Space Science

RUDN University, Moscow

---

# 📜 License

This project is developed for academic and research purposes.
