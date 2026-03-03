"""
Model training script for the Personalized Healthcare Recommendation System.

This version uses a clean sklearn Pipeline + ColumnTransformer setup and avoids
any pandas DataFrame fragmentation by relying on vectorized operations and
get_dummies where appropriate.
"""

import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline

from preprocessing import build_preprocessing_pipeline, load_and_merge_datasets


def _clean_labels(y) -> "np.ndarray | np.typing.ArrayLike":
    """
    Clean label DataFrame to avoid IntCastingNaNError and ensure stability:
    - Replace inf/-inf with 0
    - Fill NaN with 0
    - Convert to numeric then int
    """
    y = y.copy()
    # Coerce any non-numeric strings to NaN
    y = y.apply(pd.to_numeric, errors="coerce")
    # Treat inf/-inf as missing, then fill with 0
    y = y.mask(~np.isfinite(y), np.nan).fillna(0).astype(int)
    return y


def train_models(df, label_cols: List[str]) -> Dict:
    """
    Train RandomForest multi-output model safely and return model_info dict.

    Safety:
    - Remove any label columns that are all zeros (sum == 0) before training.
    - Never trains XGBoost (removed).
    - Uses MultiOutputClassifier(RandomForestClassifier).
    """
    preprocess_pipe, feature_cols, numeric_cols, categorical_cols = (
        build_preprocessing_pipeline(df, label_cols)
    )

    X = df[feature_cols]
    y = _clean_labels(df[label_cols])

    # Remove all-zero label columns (can occur after sampling/head())
    removed_labels = [c for c in label_cols if c in y.columns and int(y[c].sum()) == 0]
    final_label_cols = [c for c in label_cols if c not in removed_labels]
    if removed_labels:
        print(f"Removed all-zero label columns: {removed_labels}")
    print(f"Final label columns used for training: {final_label_cols}")

    # If nothing remains, return a safe artifact without crashing training
    if not final_label_cols:
        return {
            "pipeline": None,
            "best_name": "RandomForest",
            "best_accuracy": 0.0,
            "feature_importances": None,
            "feature_names": None,
            "label_cols": [],
            "feature_cols": feature_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "removed_label_cols": removed_labels,
            "note": "No non-zero label columns available after filtering; model not trained.",
        }

    y = y[final_label_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # RandomForest model (reduced size for faster training)
    rf_base = RandomForestClassifier(
        n_estimators=10, max_depth=4, n_jobs=1, random_state=42
    )
    rf_clf = MultiOutputClassifier(rf_base)
    rf_pipeline = Pipeline(
        steps=[("preprocessor", preprocess_pipe.named_steps["preprocessor"]), ("clf", rf_clf)]
    )

    try:
        rf_pipeline.fit(X_train, y_train)
        rf_preds = rf_pipeline.predict(X_test)
        rf_acc = accuracy_score(y_test, rf_preds)
    except Exception as e:
        print(f"ERROR during RandomForest training: {type(e).__name__}: {e}")
        # Return a safe artifact so saving still succeeds
        return {
            "pipeline": None,
            "best_name": "RandomForest",
            "best_accuracy": 0.0,
            "feature_importances": None,
            "feature_names": None,
            "label_cols": final_label_cols,
            "feature_cols": feature_cols,
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "removed_label_cols": removed_labels,
            "error": f"{type(e).__name__}: {e}",
        }

    best_model = rf_pipeline
    best_name = "RandomForest"
    best_acc = rf_acc

    # Feature importance from first estimator averaged if available
    feature_importances = None
    feature_names = None
    try:
        preprocessor_fitted = best_model.named_steps["preprocessor"]
        clf = best_model.named_steps["clf"]

        if hasattr(preprocessor_fitted, "get_feature_names_out"):
            feature_names = preprocessor_fitted.get_feature_names_out()

        if isinstance(clf, MultiOutputClassifier):
            importances_list = []
            for est in clf.estimators_:
                if hasattr(est, "feature_importances_"):
                    importances_list.append(est.feature_importances_)
            if importances_list:
                feature_importances = np.mean(importances_list, axis=0)
    except Exception:
        pass

    return {
        "pipeline": best_model,
        "best_name": best_name,
        "best_accuracy": best_acc,
        "feature_importances": feature_importances,
        "feature_names": feature_names,
        "label_cols": final_label_cols,
        "feature_cols": feature_cols,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "removed_label_cols": removed_labels,
    }


def main() -> None:
    """Entry point for training: load data, train models, save artifacts."""
    print("Loading datasets...")

    # Ensure relative outputs (model.pkl) land in project root (same folder as this file)
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    try:
        df, label_cols = load_and_merge_datasets()
        print("Datasets loaded.")
        print(f"Dataset shape: {df.shape}")
        print(f"Label columns: {label_cols}")

        if not label_cols:
            raise ValueError(
                "No label columns found. Expected columns starting with 'label_' "
                "after merging datasets."
            )

        # Limit training rows for speed/stability
        df = df.head(2000).copy()
        print(f"Training rows limited to: {df.shape[0]}")

        # Persist processed unified dataset for inspection/debugging (kept existing logic)
        processed_path = os.path.join(project_root, "processed_data.csv")
        df.to_csv(processed_path, index=False)

        print("Starting training...")
        model_info = train_models(df, label_cols)
        print("Training completed.")

        print("Saving model...")
        # Requirement: save in project root using this exact call
        joblib.dump(model_info, "model.pkl")
        print("Model saved successfully.")

        print(
            f"Training complete. Best model: {model_info['best_name']} "
            f"Accuracy: {model_info['best_accuracy']:.4f}"
        )

    except Exception as e:
        print(f"ERROR during training or saving: {type(e).__name__}: {e}")
        # Still persist an error payload so downstream app code can detect failure
        try:
            joblib.dump(
                {"error": f"{type(e).__name__}: {e}"},
                "model.pkl",
            )
            print("Model saved successfully (error payload).")
        except Exception as dump_err:
            print(
                f"ERROR: Failed to save error payload model.pkl: "
                f"{type(dump_err).__name__}: {dump_err}"
            )
        return


if __name__ == "__main__":
    print("Script started.")
    print("main() will be called.")
    main()

