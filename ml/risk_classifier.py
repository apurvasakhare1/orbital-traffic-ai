"""
risk_classifier.py
Wrapper module for collision risk classification.

This module provides a clean API for training and prediction by delegating
to the comprehensive ML pipeline in train_model.py. No code duplication -
all functionality is reused from the existing implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

# Import the actual implementation from train_model.py
from ml.train_model import (
    DATASET_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    balance_classes,
    build_models,
    get_feature_columns,
    load_dataset,
    main as run_full_pipeline,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_precision_recall_curve,
    plot_prediction_confidence,
    plot_roc_curve,
    prepare_features,
    predict_collision_risk,
    run_eda,
    save_best_model,
    split_data,
    train_and_evaluate,
)

ROOT = Path(__file__).resolve().parent.parent


def train(dataset_path: str | Path = None) -> Dict[str, Any]:
    """Train the collision risk classifier using the full ML pipeline.

    This is a wrapper function that runs the complete training and evaluation
    pipeline from train_model.py. It handles data loading, EDA, feature
    preparation, class balancing, model training, evaluation, and artifact
    persistence.

    Parameters:
        dataset_path (str | Path): Path to the ML dataset CSV. If None, uses
            the default path from train_model.py.

    Returns:
        Dict[str, Any]: Dictionary containing training results including:
            - best_model: Name of the best performing model
            - accuracy: Best model accuracy
            - precision: Best model precision
            - recall: Best model recall
            - f1_score: Best model F1 score
            - balanced_accuracy: Best model balanced accuracy
            - roc_auc: Best model ROC AUC
            - selection_score: Model selection score

    Example:
        >>> results = train()
        >>> print(f"Best model: {results['best_model']}")
        >>> print(f"Accuracy: {results['accuracy']:.2%}")
    """
    if dataset_path is not None:
        global DATASET_PATH
        DATASET_PATH = Path(dataset_path)

    # Run the full pipeline
    df = load_dataset(DATASET_PATH)
    run_eda(df)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_bal, y_train_bal, _ = balance_classes(X_train, y_train)

    comparison_df, best_metrics, best_model, metadata = train_and_evaluate(
        X_train_bal, X_test, y_train_bal, y_test
    )

    # Generate plots for the best model
    predictions = best_model.predict(X_test)
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_test, predictions)
    plot_confusion_matrix(cm, "Confusion Matrix", "confusion_matrix_best_model.png")
    plot_feature_importance(
        best_model, metadata["feature_columns"], "feature_importance_best_model.png"
    )
    plot_roc_curve(best_model, X_test, y_test, "roc_curve_best_model.png")
    plot_precision_recall_curve(
        best_model, X_test, y_test, "precision_recall_curve_best_model.png"
    )
    plot_model_comparison(comparison_df, "model_comparison.png")
    plot_prediction_confidence(best_model, X_test, y_test, "prediction_confidence.png")

    # Save the best model and artifacts
    save_best_model(best_model, best_metrics, metadata["feature_columns"])

    print("Best Model:", best_metrics["best_model"])
    print("Best Accuracy:", best_metrics["accuracy"])
    print("Best Precision:", best_metrics["precision"])
    print("Best Recall:", best_metrics["recall"])
    print("Best F1:", best_metrics["f1_score"])
    print("Completed.")

    return best_metrics


def predict(features_df: pd.DataFrame) -> pd.DataFrame:
    """Predict collision risk for satellite conjunctions using the trained model.

    This is a wrapper function that loads the persisted model artifacts and
    performs prediction on new feature data. It delegates to the
    predict_collision_risk function in train_model.py.

    Parameters:
        features_df (pd.DataFrame): Feature frame for one or more satellite
            conjunction events. Must contain the same columns as the training
            dataset (22 features). The target column should not be included.

    Returns:
        pd.DataFrame: DataFrame with prediction results including:
            - predicted_class: Numeric class (0=Low, 1=Medium, 2=High)
            - risk_label: String label ("Low", "Medium", "High")
            - probability_low: Probability of Low Risk
            - probability_medium: Probability of Medium Risk
            - probability_high: Probability of High Risk

    Raises:
        FileNotFoundError: If trained model artifacts are not found.
        ValueError: If feature columns don't match training schema.

    Example:
        >>> import pandas as pd
        >>> features = pd.DataFrame({...})  # 22 features
        >>> predictions = predict(features)
        >>> print(predictions[['risk_label', 'probability_high']])
    """
    return predict_collision_risk(features_df)


def get_model_info() -> Dict[str, Any]:
    """Get information about the trained model and its performance.

    Returns:
        Dict[str, Any]: Dictionary containing model information including:
            - best_model: Name of the trained model
            - accuracy: Model accuracy
            - precision: Model precision
            - recall: Model recall
            - f1_score: Model F1 score
            - balanced_accuracy: Balanced accuracy
            - roc_auc: ROC AUC score
            - feature_columns: List of feature names used for training

    Raises:
        FileNotFoundError: If model metrics file is not found.
    """
    import json

    metrics_path = MODELS_DIR / "model_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            "Model metrics not found. Run train() first to generate model artifacts."
        )

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    feature_columns_path = MODELS_DIR / "feature_columns.json"
    if feature_columns_path.exists():
        with open(feature_columns_path, "r") as f:
            metrics["feature_columns"] = json.load(f)

    return metrics


def get_feature_list() -> list[str]:
    """Get the list of feature columns used for training.

    Returns:
        list[str]: List of feature column names (22 features).

    Example:
        >>> features = get_feature_list()
        >>> print(f"Model uses {len(features)} features")
    """
    return get_feature_columns()

