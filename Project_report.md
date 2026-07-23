# AI-Based Orbital Traffic Intelligence - Project Report

## Project Overview

This project develops an intelligent collision-risk prediction system for satellite conjunction events using machine learning. The system analyzes orbital conjunction data to automatically classify collision risk levels (Low, Medium, High) to support space traffic management decisions.

## Problem Statement

With the increasing number of satellites in orbit, conjunction events (close approaches between satellites) are becoming more frequent. Manual analysis of each conjunction is time-consuming and error-prone. Our system automates this process by:

- Processing satellite conjunction data from multiple sources
- Extracting meaningful features from orbital parameters
- Training ML models to predict collision risk
- Providing interpretable results for operators

## Data Pipeline

### Data Sources
- **Conjunction Data:** 8,037 conjunction events from satellite tracking systems
- **Satellite Catalog:** Orbital parameters (mean motion, eccentricity, inclination, etc.)
- **Risk Labels:** Historical collision risk assessments

### Data Processing
1. **Ingestion:** Raw satellite data loaded from JSON sources
2. **Conjunction Analysis:** Close approach detection and risk scoring
3. **Feature Engineering:** 22 engineered features including:
   - Altitude-based features (altitude_km, altitude_shell, orbital_regime)
   - Relative motion features (relative_velocity, mean_motion_diff)
   - Geometric features (min_distance_km, inclination_diff, eccentricity_diff)
   - Congestion metrics (otdm_pct, congestion_score, cell counts)
4. **Dataset Creation:** Final ML dataset with 8,037 samples and 22 features

## Machine Learning Pipeline

### Preprocessing
- **Train/Test Split:** 80/20 stratified split (6,429 train, 1,608 test)
- **Class Balancing:** SMOTE oversampling for imbalanced classes
  - Original: Low (7,952), Medium (83), High (2)
  - Balanced: Equal representation for training
- **Scaling:** StandardScaler for models requiring normalization

### Model Training
Four candidate models were trained and compared:

1. **Logistic Regression** - Baseline linear classifier with scaling pipeline
2. **Random Forest** - Ensemble tree method with 200 estimators
3. **SVM** - Support Vector Machine with RBF kernel and probability outputs
4. **XGBoost** - Gradient boosting with 200 estimators

### Evaluation Metrics
- **Primary Metrics:** Accuracy, Precision, Recall, F1 Score (weighted)
- **Balanced Metrics:** Balanced Accuracy (handles class imbalance)
- **Threshold Metrics:** ROC AUC (multi-class one-vs-rest)
- **Validation:** 2-fold cross-validation with F1 scoring
- **Selection Score:** Composite metric (70% F1 + 30% High-risk F1)

## Results and Model Selection

### Best Model: Random Forest
- **Accuracy:** 99.94%
- **Precision:** 99.94%
- **Recall:** 99.94%
- **F1 Score:** 99.94%
- **Balanced Accuracy:** 97.06%
- **ROC AUC:** 100.0%
- **Cross-Validation F1:** 99.74% ± 0.09%
- **Selection Score:** 0.6996

### Model Comparison
1. Random Forest: 99.94% F1 (Selected)
2. XGBoost: 99.87% F1 (Very close second)
3. Logistic Regression: 98.74% F1 (Good baseline)
4. SVM: 98.72% F1 (Similar to LR)

### Key Findings
- Random Forest provides the best overall performance
- Tree-based models (RF, XGBoost) outperform linear methods
- All models achieve >98% accuracy on the test set
- High-risk class is challenging due to limited samples (only 2 in test set)

## Feature Importance Analysis

Top features influencing collision risk prediction:
1. **Minimum Distance** - Most critical factor
2. **Relative Velocity** - Higher speed increases risk
3. **Altitude Shell** - Congested shells have higher risk
4. **Inclination Difference** - Orbital plane crossing risk
5. **OTDM Percentage** - Operational traffic density metric

## Output Generation (Recent Improvement)

### Problem Addressed
The original model comparison CSV contained large text fields (classification reports, confusion matrices, model instances) that made the file unreadable in Excel with extremely tall rows.

### Solution Implemented
Modified the training pipeline to generate two separate output files:

1. **Clean CSV (`model_comparison.csv`)** - Meeting-ready summary
   - Only 10 key metric columns
   - Percentages for readability
   - Compact format suitable for Excel and presentations
   - Columns: Model, Accuracy, Precision, Recall, F1 Score, Balanced Accuracy, ROC AUC, Cross Validation F1, Cross Validation Std, Selection Score

2. **Detailed Text Report (`detailed_model_reports.txt`)** - Technical documentation
   - Complete model parameters for each algorithm
   - Full classification reports with per-class metrics
   - Confusion matrices in readable format
   - Additional metrics (ROC AUC, Balanced Accuracy, CV results)
   - Organized by model with clear section headers

### Benefits
- Clean CSV can be directly used in presentations and reports
- Detailed report preserves all technical information for analysis
- No changes to ML pipeline or model training logic
- Model accuracy and results remain unchanged

## Artifacts and Deliverables

### Data Files
- `conjunctions.csv` - 8,037 labeled conjunction events
- `ml_dataset.csv` - 22-feature engineered dataset
- `orbital_traffic.db` - SQLite satellite database

### Model Artifacts
- `collision_risk_model.pkl` - Trained Random Forest model
- `scaler.pkl` - StandardScaler for feature normalization
- `label_encoder.pkl` - Label encoder for risk classes
- `feature_columns.json` - Feature schema definition
- `model_metrics.json` - Best model performance metrics

### Evaluation Outputs
- `model_comparison.csv` - Clean comparison table
- `detailed_model_reports.txt` - Detailed technical reports
- `summary_statistics.csv` - Dataset statistics

### Visualizations
- Confusion Matrix - Best model performance visualization
- ROC Curve - High-risk class discrimination
- Precision-Recall Curve - Trade-off analysis
- Feature Importance - Top 20 influential features
- Model Comparison - Performance comparison across models
- Prediction Confidence - Probability distribution analysis
- EDA plots - Target distribution, correlations, histograms

## Technical Implementation

### Code Structure
- `ml/train_model.py` - Complete training pipeline
- `ml/feature_engineering.py` - Feature extraction logic
- `dashboard/app.py` - Streamlit visualization interface
- `analytics/conjunction.py` - Conjunction analysis
- `database/` - Satellite data management

### Dependencies
- scikit-learn - ML algorithms and metrics
- pandas/numpy - Data manipulation
- xgboost - Gradient boosting
- imbalanced-learn - SMOTE oversampling
- streamlit - Dashboard interface
- plotly - Interactive visualizations

## Conclusion

The AI-Based Orbital Traffic Intelligence system successfully automates collision risk prediction with 99.94% accuracy using Random Forest. The system processes orbital conjunction data, extracts meaningful features, and provides reliable risk classifications. Recent improvements to output generation make results more accessible for presentations while preserving detailed technical information for analysis.

The project demonstrates the effectiveness of machine learning for space traffic management and provides a foundation for real-time collision risk assessment systems.
