import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names across all datasets."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace("-", "_")
    )
    return df


def slugify_label(name: str) -> str:
    """Create a safe identifier from a disease/condition name."""
    name = str(name).strip().lower()
    name = pd.Series([name]).str.replace(r"[^a-z0-9]+", "_", regex=True).iloc[0]
    return name.strip("_")


def load_symptom_severity_map(path: str) -> Dict[str, float]:
    """Load mapping from symptom text to severity weight."""
    df = pd.read_csv(path)
    df = standardize_columns(df)
    df["symptom"] = df["symptom"].astype(str).str.strip().str.lower()
    return dict(zip(df["symptom"], df["weight"].astype(float)))


def _vectorized_total_symptom_severity(
    df: pd.DataFrame, severity_map: Dict[str, float]
) -> pd.Series:
    """Compute total symptom severity per row using vectorized stack/map/groupby."""
    symptom_cols = [c for c in df.columns if c.startswith("symptom_")]
    if not symptom_cols:
        return pd.Series(0.0, index=df.index)

    stacked = (
        df[symptom_cols]
        .stack()
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"": np.nan})
        .dropna()
    )

    weights = stacked.map(lambda s: severity_map.get(s, 0.0)).astype(float)
    totals = weights.groupby(level=0).sum()
    return totals.reindex(df.index).fillna(0.0)


def _engineer_lifestyle_features(df):
    import pandas as pd
    import numpy as np

    # ---- Smoking ----
    if 'smoking' in df.columns:
        df['smoking'] = df['smoking'].fillna('unknown').astype(str)
    else:
        df['smoking'] = 'unknown'

    # ---- Alcohol ----
    if 'alcohol' in df.columns:
        df['alcohol'] = df['alcohol'].fillna('unknown').astype(str)
    else:
        df['alcohol'] = 'unknown'

    # ---- Physical Activity ----
    if 'physical_activity' in df.columns:
        df['physical_activity'] = df['physical_activity'].fillna('unknown').astype(str)
    else:
        df['physical_activity'] = 'unknown'

    return df


def load_and_merge_datasets() -> Tuple[pd.DataFrame, List[str]]:
    """Load all datasets, engineer labels and features, and return unified DataFrame."""
    # Base data
    diabetes = standardize_columns(
        pd.read_csv(os.path.join(DATA_DIR, "diabetes.csv"))
    )
    healthcare = standardize_columns(
        pd.read_csv(os.path.join(DATA_DIR, "healthcare_dataset.csv"))
    )
    sleep = standardize_columns(
        pd.read_csv(
            os.path.join(DATA_DIR, "Sleep_health_and_lifestyle_dataset.csv")
        )
    )
    stroke = standardize_columns(
        pd.read_csv(os.path.join(DATA_DIR, "healthcare-dataset-stroke-data.csv"))
    )
    symptom_df = standardize_columns(
        pd.read_csv(os.path.join(DATA_DIR, "dataset.csv"))
    )
    severity_map = load_symptom_severity_map(
        os.path.join(DATA_DIR, "Symptom-severity.csv")
    )

    # Diabetes label
    if "outcome" in diabetes.columns:
        diabetes = _engineer_lifestyle_features(diabetes)
        diabetes["label_diabetes"] = diabetes["outcome"].astype(int)
        diabetes = diabetes.drop(columns=["outcome"])

    # Stroke label
    if "stroke" in stroke.columns:
        stroke = _engineer_lifestyle_features(stroke)
        stroke["label_stroke"] = stroke["stroke"].astype(int)
        stroke = stroke.drop(columns=["stroke"])

    # Sleep disorders as multi-label using get_dummies
    if "sleep_disorder" in sleep.columns:
        sleep = _engineer_lifestyle_features(sleep)
        sd_dummies = pd.get_dummies(
            sleep["sleep_disorder"].fillna("None"), prefix="label_sleep"
        )
        # Drop 'None' label if present
        none_cols = [
            c for c in sd_dummies.columns if c.lower().endswith("_none")
        ]
        sd_dummies = sd_dummies.drop(columns=none_cols, errors="ignore")
        sleep = pd.concat(
            [sleep.drop(columns=["sleep_disorder"]), sd_dummies], axis=1
        )

    # Healthcare medical_condition labels via get_dummies
    if "medical_condition" in healthcare.columns:
        healthcare = _engineer_lifestyle_features(healthcare)
        mc_dummies = pd.get_dummies(
            healthcare["medical_condition"].astype(str).str.strip(),
            prefix="label",
        )
        healthcare = pd.concat(
            [healthcare.drop(columns=["medical_condition"]), mc_dummies], axis=1
        )

    # Symptom-disease labels and total_symptom_severity
    if "disease" in symptom_df.columns:
        # Vectorized total symptom severity
        symptom_df["total_symptom_severity"] = _vectorized_total_symptom_severity(
            symptom_df, severity_map
        )
        dis_dummies = pd.get_dummies(
            symptom_df["disease"].astype(str).str.strip(), prefix="label"
        )
        symptom_df = pd.concat(
            [symptom_df.drop(columns=["disease"]), dis_dummies], axis=1
        )

    # Merge all rows (outer-join style via concat + align)
    frames = [diabetes, stroke, sleep, healthcare, symptom_df]
    full_df = pd.concat(frames, axis=0, ignore_index=True, sort=False)

    # Remove duplicate rows if any
    full_df = full_df.drop_duplicates()

    # Label columns are all prefixed by "label_"
    label_cols = [c for c in full_df.columns if c.startswith("label_")]
    return full_df, label_cols


def build_preprocessing_pipeline(
    df: pd.DataFrame, label_cols: List[str]
) -> Tuple[Pipeline, List[str], List[str], List[str]]:
    """
    Build a full sklearn Pipeline:
    - SimpleImputer (mean/most_frequent)
    - OneHotEncoder
    - StandardScaler
    """
    feature_cols = [c for c in df.columns if c not in label_cols]
    X = df[feature_cols]

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                # Use sparse output to avoid creating massive dense arrays
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline, feature_cols, numeric_cols, categorical_cols

