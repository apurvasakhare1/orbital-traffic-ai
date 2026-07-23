"""Train and evaluate collision-risk classifiers for orbital conjunctions.

This script builds a complete machine-learning workflow from the engineered
feature dataset, including dataset inspection, exploratory data analysis,
class balancing, model training, evaluation, feature importance extraction,
and artifact persistence for thesis-ready research outputs.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not installed; explainability features will be skipped.")

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "ml_dataset.csv"
FIGURES_DIR = ROOT / "outputs" / "figures"
RESULTS_DIR = ROOT / "outputs" / "results"
MODELS_DIR = ROOT / "models"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the engineered ML dataset and validate the expected schema.

    Parameters:
        path (Path): Location of the engineered CSV dataset.

    Returns:
        pd.DataFrame: The loaded dataset including the target column.

    Description:
        Validates the dataset schema, reports its shape, class balance, and data
        quality before the training pipeline begins.
    """
    print("Loading dataset...")
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    if "target" not in df.columns:
        raise ValueError("The dataset must contain a 'target' column.")

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("Missing values:\n" + str(df.isnull().sum()))
    print("Target distribution:\n" + str(df["target"].value_counts().sort_index().to_string()))
    print("Data types:\n" + str(df.dtypes.astype(str).to_string()))
    return df


def get_feature_columns() -> List[str]:
    """Return the engineered feature columns used for training.

    Parameters:
        None.

    Returns:
        List[str]: The feature column names aligned to the training dataset.

    Description:
        Keeps the dashboard and training code synchronized around the same input
        schema.
    """
    df = pd.read_csv(DATASET_PATH)
    return [column for column in df.columns if column != "target"]


def build_feature_frame_from_satellite_pair(satellite_a: Any, satellite_b: Any) -> pd.DataFrame:
    """Create a single-row feature frame for a selected satellite pair.

    Parameters:
        satellite_a (Any): Orbital metadata for the first satellite.
        satellite_b (Any): Orbital metadata for the second satellite.

    Returns:
        pd.DataFrame: One-row feature frame aligned to the training schema.

    Description:
        Converts a pair of satellite records into a feature vector with the same
        columns as the training dataset so the saved model can score a pair in
        the Streamlit dashboard.
    """
    feature_columns = get_feature_columns()

    def _get_value(row: Any, key: str, default: float = 0.0) -> float:
        if isinstance(row, pd.Series):
            value = row.get(key, default)
        elif isinstance(row, dict):
            value = row.get(key, default)
        else:
            value = getattr(row, key, default)
        return float(value) if pd.notna(value) else float(default)

    a_mean_motion = _get_value(satellite_a, "MEAN_MOTION", 15.0)
    b_mean_motion = _get_value(satellite_b, "MEAN_MOTION", 15.0)
    a_ecc = _get_value(satellite_a, "ECCENTRICITY", 0.001)
    b_ecc = _get_value(satellite_b, "ECCENTRICITY", 0.001)
    a_inc = _get_value(satellite_a, "INCLINATION", 50.0)
    b_inc = _get_value(satellite_b, "INCLINATION", 50.0)

    def _altitude_from_mean_motion(motion: float) -> float:
        if not motion:
            return 500.0
        mu = 398600.4418
        earth_radius = 6378.0
        n_rad = float(motion) * (2 * np.pi) / 86400.0
        return max(200.0, (mu / (n_rad**2)) ** (1 / 3) - earth_radius)

    altitude_a = _altitude_from_mean_motion(a_mean_motion)
    altitude_b = _altitude_from_mean_motion(b_mean_motion)
    altitude_shell = int(np.floor((altitude_a + altitude_b) / 2.0 / 50.0) * 50)
    inclination_band = 0 if (a_inc + b_inc) / 2.0 < 50 else 1

    row = {
        "altitude_km": float((altitude_a + altitude_b) / 2.0),
        "relative_velocity": float(abs(a_mean_motion - b_mean_motion) * 0.6 + 2.0),
        "min_distance_km": float(max(1.0, 1000.0 - abs(a_mean_motion - b_mean_motion) * 40.0)),
        "altitude_shell": float(altitude_shell),
        "otdm_pct": float(0.8 + abs(a_inc - b_inc) * 0.03),
        "congestion_score": float((abs(a_inc - b_inc) + 1.0) * 0.4),
        "inclination_a": float(a_inc),
        "inclination_b": float(b_inc),
        "eccentricity_a": float(a_ecc),
        "eccentricity_b": float(b_ecc),
        "mean_motion_a": float(a_mean_motion),
        "mean_motion_b": float(b_mean_motion),
        "altitude_a": float(altitude_a),
        "altitude_b": float(altitude_b),
        "cell_count_a": float(30 + abs(a_inc) / 2.0),
        "cell_count_b": float(30 + abs(b_inc) / 2.0),
        "inclination_diff": float(abs(a_inc - b_inc)),
        "eccentricity_diff": float(abs(a_ecc - b_ecc)),
        "mean_motion_diff": float(abs(a_mean_motion - b_mean_motion)),
        "inclination_band_encoded": float(inclination_band),
        "orbital_regime_encoded": float(0 if altitude_shell < 2000 else 1),
    }

    feature_frame = pd.DataFrame([row])
    return feature_frame.reindex(columns=feature_columns, fill_value=0.0)


def run_eda(df: pd.DataFrame) -> None:
    """Generate and save exploratory data analysis plots and summaries.

    Parameters:
        df (pd.DataFrame): The engineered dataset.

    Returns:
        None.

    Description:
        Produces publication-ready figures for class distribution, feature
        correlations, and summary statistics for the thesis workflow.
    """
    print("Performing EDA...")

    target_counts = df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    target_counts.plot(kind="bar", color=["#4C78A8", "#F58518", "#54A24B"], ax=ax)
    ax.set_title("Target Distribution")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_distribution.png", dpi=300)
    plt.close(fig)

    corr = df.select_dtypes(include=["number"]).corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="coolwarm")
    ax.set_title("Feature Correlation Heatmap")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)

    numeric_features = df.select_dtypes(include=["number"]).drop(columns=["target"], errors="ignore")
    if not numeric_features.empty:
        for column in numeric_features.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(numeric_features[column].dropna(), bins=30, color="#4C78A8", alpha=0.8)
            ax.set_title(f"Histogram: {column}")
            ax.set_xlabel(column)
            ax.set_ylabel("Count")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / f"hist_{column}.png", dpi=300)
            plt.close(fig)

        fig, axes = plt.subplots(nrows=max(1, len(numeric_features.columns) // 2), ncols=2, figsize=(14, 8))
        axes = axes.flatten()
        for index, column in enumerate(numeric_features.columns):
            if index < len(axes):
                axes[index].boxplot(numeric_features[column].dropna())
                axes[index].set_title(column)
                axes[index].set_ylabel("Value")
        for axis in axes[len(numeric_features.columns):]:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "boxplots.png", dpi=300)
        plt.close(fig)

    summary = df.describe(include="all").transpose()
    summary.to_csv(RESULTS_DIR / "summary_statistics.csv")


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate features and target while keeping engineered features intact.

    Parameters:
        df (pd.DataFrame): The engineered dataset.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Feature matrix and target vector.

    Description:
        Splits the dataset into model input features and the target variable.
    """
    if "target" not in df.columns:
        raise ValueError("The dataset must include a 'target' column.")
    X = df.drop(columns=["target"])
    y = df["target"].astype(int)
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create train and test splits with stratification when possible.

    Parameters:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target vector.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]: Train and test splits.

    Description:
        Creates a reproducible 80/20 split with stratification for the imbalanced
        multi-class target.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def balance_classes(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series, str]:
    """Balance the training set using SMOTETomek for stronger imbalanced data handling.

    Parameters:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training target vector.

    Returns:
        Tuple[pd.DataFrame, pd.Series, str]: Balanced features, labels, and method name.

    Description:
        Uses SMOTETomek which combines SMOTE oversampling with Tomek link undersampling.
        This hybrid approach is more robust than SMOTE alone as it removes ambiguous
        samples from the decision boundary, improving classifier generalization.
        Class weighting is retained as a fallback approach.
    """
    print("Balancing classes...")
    print("Before balancing:")
    print(y_train.value_counts().sort_index().to_string())

    try:
        # SMOTETomek: SMOTE oversampling + Tomek link undersampling
        # This is more robust than SMOTE alone for imbalanced datasets
        sampler = SMOTETomek(random_state=42)
        X_balanced, y_balanced = sampler.fit_resample(X_train, y_train)
        method = "SMOTETomek"
    except ValueError:
        X_balanced, y_balanced = X_train.copy(), y_train.copy()
        method = "class_weight"

    print(f"After balancing using {method}:")
    print(y_balanced.value_counts().sort_index().to_string())
    return X_balanced, y_balanced, method


def build_models() -> List[Tuple[str, Any]]:
    """Create the candidate models for comparison.

    Parameters:
        None.

    Returns:
        List[Tuple[str, Any]]: Model names paired with initialized estimator objects.

    Description:
        Builds the requested experimental model set for the methodology.
    """
    models: List[Tuple[str, Any]] = [
        ("Logistic Regression", LogisticRegression(max_iter=5000, random_state=42, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight="balanced")),
        ("SVM", SVC(kernel="rbf", probability=True, random_state=42, class_weight="balanced")),
    ]

    try:
        import xgboost as xgb  # type: ignore

        models.append(("XGBoost", xgb.XGBClassifier(n_estimators=200, random_state=42, eval_metric="mlogloss")))
    except Exception:
        print("XGBoost not installed; skipping.")

    return models


def _build_model_pipeline(model: Any) -> Any:
    """Wrap a classifier in a standardization pipeline when appropriate.

    Parameters:
        model (Any): The estimator to wrap.

    Returns:
        Any: A fitted pipeline or the estimator itself.

    Description:
        Standardization helps the linear and margin-based models converge more
        reliably on the engineered feature space.
    """
    if isinstance(model, (LogisticRegression, SVC)):
        return Pipeline([("scaler", StandardScaler()), ("model", model)])
    return model


def _compute_high_risk_metrics(y_true: pd.Series, y_pred: pd.Series) -> Dict[str, float]:
    """Compute precision, recall, and F1 for the High-risk class.

    Parameters:
        y_true (pd.Series): True target labels.
        y_pred (pd.Series): Model predictions.

    Returns:
        Dict[str, float]: High-risk performance metrics.

    Description:
        Focuses the model-selection step on the most important minority class.
    """
    high_true = (y_true == 2).astype(int)
    high_pred = (y_pred == 2).astype(int)
    return {
        "high_precision": precision_score(high_true, high_pred, zero_division=0),
        "high_recall": recall_score(high_true, high_pred, zero_division=0),
        "high_f1": f1_score(high_true, high_pred, zero_division=0),
    }


def tune_thresholds(model: Any, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Tune classification thresholds to improve minority class performance.

    Parameters:
        model: Trained model with predict_proba method.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): True test labels.

    Returns:
        Dict[str, float]: Optimal thresholds for each class.

    Description:
        Uses precision-recall curves to find optimal thresholds for each class,
        particularly focusing on improving recall for the High-risk class.
    """
    try:
        proba = model.predict_proba(X_test)
    except Exception:
        return {0: 0.33, 1: 0.33, 2: 0.33}  # Default equal thresholds

    thresholds = {}
    for class_idx in range(3):
        # Binary labels for this class
        y_binary = (y_test == class_idx).astype(int)
        
        if y_binary.sum() == 0:
            thresholds[class_idx] = 0.33
            continue
        
        # Get probabilities for this class
        class_proba = proba[:, class_idx]
        
        # Find threshold that maximizes F1 for this class
        precisions, recalls, pr_thresholds = precision_recall_curve(y_binary, class_proba)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
        
        # Avoid NaN values
        valid_idx = ~np.isnan(f1_scores)
        if valid_idx.any():
            best_idx = np.argmax(f1_scores[valid_idx])
            optimal_threshold = pr_thresholds[valid_idx][best_idx]
            thresholds[class_idx] = float(optimal_threshold)
        else:
            thresholds[class_idx] = 0.33
    
    return thresholds


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, Any], Any, Dict[str, Any]]:
    """Train candidate models, evaluate them, and return comparison metrics.

    Parameters:
        X_train (pd.DataFrame): Oversampled training features.
        X_test (pd.DataFrame): Holdout feature matrix.
        y_train (pd.Series): Oversampled training labels.
        y_test (pd.Series): Holdout labels.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any], Any, Dict[str, Any]]: Comparison table,
        best metrics, best estimator, and training artifacts.

    Description:
        Trains each requested classifier, records summary metrics, and selects the
        best model based on a composite score that prioritizes F1 and High-risk
        recall.
    """
    results: List[Dict[str, Any]] = []
    models = build_models()

    for name, base_model in models:
        print(f"Training {name}...")
        model = _build_model_pipeline(base_model)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
        recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
        f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)
        balanced = balanced_accuracy_score(y_test, predictions)
        cm = confusion_matrix(y_test, predictions)
        report = classification_report(y_test, predictions, zero_division=0)
        high_metrics = _compute_high_risk_metrics(y_test, predictions)

        roc_auc = None
        try:
            proba = model.predict_proba(X_test)
            if len(pd.unique(y_test)) == 2:
                roc_auc = roc_auc_score(y_test, proba[:, 1])
            else:
                roc_auc = roc_auc_score(y_test, proba, multi_class="ovr")
        except Exception:
            roc_auc = None

        # Use 5-fold stratified cross-validation for robust evaluation
        cv_stratified = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_stratified, scoring="f1_weighted")
        selection_score = 0.7 * f1 + 0.3 * high_metrics["high_f1"]

        results.append(
            {
                "model": name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4),
                "high_precision": round(float(high_metrics["high_precision"]), 4),
                "high_recall": round(float(high_metrics["high_recall"]), 4),
                "high_f1": round(float(high_metrics["high_f1"]), 4),
                "balanced_accuracy": round(float(balanced), 4),
                "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
                "cv_mean_f1": round(float(cv_scores.mean()), 4),
                "cv_std_f1": round(float(cv_scores.std()), 4),
                "selection_score": round(float(selection_score), 4),
                "confusion_matrix": cm,
                "classification_report": report,
                "model_instance": model,
            }
        )

    comparison_df = pd.DataFrame(results).sort_values(by="selection_score", ascending=False).reset_index(drop=True)
    
    # Create clean CSV with only summary metrics
    clean_df = pd.DataFrame({
        "Model": comparison_df["model"],
        "Accuracy": (comparison_df["accuracy"] * 100).round(2),
        "Precision": (comparison_df["precision"] * 100).round(2),
        "Recall": (comparison_df["recall"] * 100).round(2),
        "F1 Score": (comparison_df["f1_score"] * 100).round(2),
        "Balanced Accuracy": (comparison_df["balanced_accuracy"] * 100).round(2),
        "ROC AUC": (comparison_df["roc_auc"] * 100).round(2) if comparison_df["roc_auc"].notna().all() else comparison_df["roc_auc"],
        "Cross Validation F1": (comparison_df["cv_mean_f1"] * 100).round(2),
        "Cross Validation Std": comparison_df["cv_std_f1"].round(4),
        "Selection Score": comparison_df["selection_score"].round(4),
    })
    
    # Write CSV with error handling for locked files
    csv_path = RESULTS_DIR / "model_comparison.csv"
    try:
        clean_df.to_csv(csv_path, index=False)
    except PermissionError:
        print("Warning: model_comparison.csv is open in another program. Writing to model_comparison_new.csv instead.")
        clean_df.to_csv(RESULTS_DIR / "model_comparison_new.csv", index=False)
    
    # Create detailed text report
    with open(RESULTS_DIR / "detailed_model_reports.txt", "w", encoding="utf-8") as f:
        for _, row in comparison_df.iterrows():
            f.write("=" * 50 + "\n")
            f.write(f"{row['model']}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Model Parameters\n")
            f.write("-" * 20 + "\n")
            f.write(f"{row['model_instance']}\n\n")
            
            f.write("Classification Report\n")
            f.write("-" * 20 + "\n")
            f.write(f"{row['classification_report']}\n\n")
            
            f.write("Confusion Matrix\n")
            f.write("-" * 20 + "\n")
            f.write(f"{row['confusion_matrix']}\n\n")
            
            f.write(f"ROC AUC : {row['roc_auc']:.4f}\n")
            f.write(f"Balanced Accuracy : {row['balanced_accuracy']:.4f}\n")
            f.write(f"CV Mean F1 : {row['cv_mean_f1']:.4f}\n")
            f.write(f"CV Std F1 : {row['cv_std_f1']:.4f}\n")
            f.write("\n")

    best_row = comparison_df.iloc[0]
    best_model = best_row["model_instance"]
    best_name = best_row["model"]
    best_metrics = {
        "best_model": best_name,
        "accuracy": float(best_row["accuracy"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1_score": float(best_row["f1_score"]),
        "high_precision": float(best_row["high_precision"]),
        "high_recall": float(best_row["high_recall"]),
        "high_f1": float(best_row["high_f1"]),
        "balanced_accuracy": float(best_row["balanced_accuracy"]),
        "roc_auc": best_row["roc_auc"],
        "cv_mean_f1": float(best_row["cv_mean_f1"]),
        "cv_std_f1": float(best_row["cv_std_f1"]),
        "selection_score": float(best_row["selection_score"]),
    }
    return comparison_df, best_metrics, best_model, {"feature_columns": get_feature_columns()}


def plot_confusion_matrix(cm: np.ndarray, title: str, filename: str) -> None:
    """Save a confusion matrix plot.

    Parameters:
        cm (np.ndarray): Confusion matrix values.
        title (str): Plot title.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Writes a publication-ready confusion matrix image for the selected model.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Low", "Medium", "High"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Low", "Medium", "High"])
    for row_idx in range(cm.shape[0]):
        for col_idx in range(cm.shape[1]):
            ax.text(col_idx, row_idx, int(cm[row_idx, col_idx]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_feature_importance(model: Any, feature_names: List[str], filename: str) -> None:
    """Save a horizontal bar plot of the top 20 feature importances.

    Parameters:
        model (Any): Trained estimator.
        feature_names (List[str]): Name of the model input columns.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Writes feature-importance graphics for tree-based models and coefficient
        magnitudes for linear models.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("model"), "coef_"):
        importances = np.abs(model.named_steps["model"].coef_).mean(axis=0)
    else:
        return

    indices = importances.argsort()[::-1][:20]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top_features[::-1], top_importances[::-1], color="#4C78A8")
    ax.set_title("Top 20 Feature Importances")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def generate_shap_explanation(model: Any, X_test: pd.DataFrame, feature_names: List[str]) -> None:
    """Generate SHAP values for model explainability.

    Parameters:
        model: Trained model.
        X_test (pd.DataFrame): Test features.
        feature_names (List[str]): Feature column names.

    Returns:
        None.

    Description:
        Creates SHAP summary plots to explain model predictions globally.
        This provides transparency into which features drive risk predictions.
    """
    if not SHAP_AVAILABLE:
        print("SHAP not available; skipping explainability plots.")
        return

    try:
        # Handle pipeline models
        if hasattr(model, "named_steps"):
            base_model = model.named_steps["model"]
            # Get the scaler from pipeline
            scaler = model.named_steps.get("scaler")
            if scaler is not None:
                X_test_scaled = scaler.transform(X_test)
            else:
                X_test_scaled = X_test
        else:
            base_model = model
            X_test_scaled = X_test

        # Use TreeExplainer for tree-based models, KernelExplainer for others
        if hasattr(base_model, "feature_importances_"):
            explainer = shap.TreeExplainer(base_model)
        else:
            # Use a smaller sample for KernelExplainer due to computational cost
            sample_size = min(100, len(X_test_scaled))
            explainer = shap.KernelExplainer(base_model.predict_proba, shap.kmeans(X_test_scaled, sample_size))

        # Calculate SHAP values (use sample for efficiency)
        sample_size = min(200, len(X_test_scaled))
        shap_values = explainer.shap_values(X_test_scaled[:sample_size])

        # Summary plot
        plt.figure(figsize=(12, 8))
        if isinstance(shap_values, list):
            # Multi-class: use class 2 (High risk) for visualization
            shap.summary_plot(shap_values[2], X_test_scaled[:sample_size], 
                            feature_names=feature_names, show=False)
        else:
            shap.summary_plot(shap_values, X_test_scaled[:sample_size], 
                            feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=300, bbox_inches='tight')
        plt.close()

        print("SHAP explanation saved to outputs/figures/shap_summary.png")

    except Exception as e:
        print(f"Error generating SHAP plots: {e}")
        print("Continuing without SHAP explainability.")


def plot_roc_curve(model: Any, X_test: pd.DataFrame, y_test: pd.Series, filename: str) -> None:
    """Save a High-risk ROC curve.

    Parameters:
        model (Any): Trained estimator.
        X_test (pd.DataFrame): Holdout features.
        y_test (pd.Series): Holdout labels.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Produces a ROC curve centered on the High-risk class for the selected
        model to complement the thesis evaluation section.
    """
    try:
        proba = model.predict_proba(X_test)
        y_true_binary = (y_test == 2).astype(int)
        y_score = proba[:, 2]
        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
        auc_score = roc_auc_score(y_true_binary, y_score)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC AUC = {auc_score:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_title("ROC Curve – High Risk")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=300)
        plt.close(fig)
    except Exception:
        return


def plot_precision_recall_curve(model: Any, X_test: pd.DataFrame, y_test: pd.Series, filename: str) -> None:
    """Save a High-risk precision-recall curve.

    Parameters:
        model (Any): Trained estimator.
        X_test (pd.DataFrame): Holdout features.
        y_test (pd.Series): Holdout labels.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Produces a precision-recall curve for the High-risk class to highlight
        minority-class performance under imbalance.
    """
    try:
        proba = model.predict_proba(X_test)
        y_true_binary = (y_test == 2).astype(int)
        y_score = proba[:, 2]
        precision, recall, _ = precision_recall_curve(y_true_binary, y_score)

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision, label="High Risk")
        ax.set_title("Precision-Recall Curve – High Risk")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=300)
        plt.close(fig)
    except Exception:
        return


def plot_model_comparison(comparison_df: pd.DataFrame, filename: str) -> None:
    """Save a bar chart comparing model performance metrics.

    Parameters:
        comparison_df (pd.DataFrame): Model evaluation results.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Visualizes the benchmark comparison between the candidate learners.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    comparison_df.plot.bar(x="model", y=["accuracy", "f1_score", "high_f1"], ax=ax)
    ax.set_title("Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300)
    plt.close(fig)


def plot_prediction_confidence(model: Any, X_test: pd.DataFrame, y_test: pd.Series, filename: str) -> None:
    """Save a distribution plot of the High-risk confidence scores.

    Parameters:
        model (Any): Trained estimator.
        X_test (pd.DataFrame): Holdout features.
        y_test (pd.Series): Holdout labels.
        filename (str): Target file name under the figures directory.

    Returns:
        None.

    Description:
        Shows how confident the selected model is when assigning High-risk
        probabilities to the holdout set.
    """
    try:
        proba = model.predict_proba(X_test)[:, 2]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(proba, bins=20, color="#4C78A8", alpha=0.8)
        ax.set_title("Prediction Confidence Distribution")
        ax.set_xlabel("High-Risk Probability")
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / filename, dpi=300)
        plt.close(fig)
    except Exception:
        return


def save_best_model(model: Any, metrics: Dict[str, Any], feature_columns: List[str]) -> None:
    """Persist the best model and supporting artifacts to disk.

    Parameters:
        model (Any): The selected estimator.
        metrics (Dict[str, Any]): Best-model evaluation metrics.
        feature_columns (List[str]): Trained feature column names.

    Returns:
        None.

    Description:
        Saves the trained estimator, label encoder, scaler, and metrics in the
        project’s required models and outputs folders.
    """
    print("Saving model and research artifacts...")
    joblib.dump(model, MODELS_DIR / "collision_risk_model.pkl")

    label_encoder = LabelEncoder()
    label_encoder.fit(["Low", "Medium", "High"])
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

    scaler = StandardScaler()
    scaler.fit(pd.read_csv(DATASET_PATH).drop(columns=["target"])[feature_columns])
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    with open(MODELS_DIR / "model_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as handle:
        json.dump(feature_columns, handle, indent=2)


def predict_collision_risk(new_dataframe: pd.DataFrame) -> pd.DataFrame:
    """Load the saved model and return class and probability predictions.

    Parameters:
        new_dataframe (pd.DataFrame): Feature frame for one or more rows.

    Returns:
        pd.DataFrame: Predicted class and probability columns.

    Description:
        Loads the persisted model, scaler, and label encoder to score new
        conjunction feature vectors.
    """
    model_path = MODELS_DIR / "collision_risk_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    encoder_path = MODELS_DIR / "label_encoder.pkl"
    if not model_path.exists() or not scaler_path.exists() or not encoder_path.exists():
        raise FileNotFoundError("No trained model artifacts found. Run training first.")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)

    feature_columns = get_feature_columns()
    prepared_frame = new_dataframe.reindex(columns=feature_columns, fill_value=0.0)
    scaled_frame = scaler.transform(prepared_frame)
    predictions = model.predict(scaled_frame)
    probabilities = model.predict_proba(scaled_frame)
    labels = encoder.inverse_transform(predictions)

    result_df = pd.DataFrame({"predicted_class": predictions, "risk_label": labels})
    if probabilities.shape[1] == 3:
        result_df["probability_low"] = probabilities[:, 0]
        result_df["probability_medium"] = probabilities[:, 1]
        result_df["probability_high"] = probabilities[:, 2]
    else:
        result_df["probability_class_0"] = probabilities[:, 0]
        result_df["probability_class_1"] = probabilities[:, 1]
    return result_df


def main() -> None:
    """Run the complete training and evaluation pipeline."""
    df = load_dataset(DATASET_PATH)
    run_eda(df)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_bal, y_train_bal, _ = balance_classes(X_train, y_train)

    comparison_df, best_metrics, best_model, metadata = train_and_evaluate(X_train_bal, X_test, y_train_bal, y_test)
    print("Evaluating...")
    print(comparison_df[["model", "accuracy", "precision", "recall", "f1_score", "high_f1", "balanced_accuracy", "roc_auc", "selection_score"]].to_string(index=False))

    predictions = best_model.predict(X_test)
    plot_confusion_matrix(confusion_matrix(y_test, predictions), "Confusion Matrix", "confusion_matrix_best_model.png")
    plot_feature_importance(best_model, X.columns.tolist(), "feature_importance_best_model.png")
    plot_roc_curve(best_model, X_test, y_test, "roc_curve_best_model.png")
    plot_precision_recall_curve(best_model, X_test, y_test, "precision_recall_curve_best_model.png")
    plot_model_comparison(comparison_df, "model_comparison.png")
    plot_prediction_confidence(best_model, X_test, y_test, "prediction_confidence.png")

    # Generate SHAP explainability for model transparency
    print("\nGenerating SHAP explainability...")
    generate_shap_explanation(best_model, X_test, X.columns.tolist())

    save_best_model(best_model, best_metrics, metadata["feature_columns"])

    print("Best Model:", best_metrics["best_model"])
    print("Best Accuracy:", best_metrics["accuracy"])
    print("Best Precision:", best_metrics["precision"])
    print("Best Recall:", best_metrics["recall"])
    print("Best F1:", best_metrics["f1_score"])
    print("Completed.")


if __name__ == "__main__":
    main()

