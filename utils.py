import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase with underscores instead of spaces."""
    df = df.copy()
    df.columns = [
        re.sub(r"\s+", "_", col.strip().lower()).replace("-", "_")
        for col in df.columns
    ]
    return df


def slugify_label(name: str) -> str:
    """Create a safe column name for disease/condition labels."""
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name


def load_symptom_severity_map(path: str) -> Dict[str, float]:
    df = pd.read_csv(path)
    df = standardize_columns(df)
    symptom_col = "symptom"
    weight_col = "weight"
    mapping = {
        str(sym).strip().lower(): float(w)
        for sym, w in zip(df[symptom_col], df[weight_col])
        if pd.notna(sym) and pd.notna(w)
    }
    return mapping


def build_symptom_features_from_dataset(
    df: pd.DataFrame,
    symptom_severity_map: Dict[str, float],
    symptom_prefix: str = "symptom_",
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Convert Symptom_1... columns into weighted severity features, one column per symptom.

    For each row, every symptom column contributes its weight to a per-symptom feature.
    """
    df = df.copy()
    df = standardize_columns(df)

    symptom_cols = [c for c in df.columns if c.startswith("symptom_")]
    all_symptoms: Dict[str, None] = {}

    # First pass to collect all symptom names
    for col in symptom_cols:
        for v in df[col].dropna().astype(str):
            key = v.strip().lower()
            if key:
                all_symptoms[key] = None

    feature_cols: List[str] = []
    for sym in sorted(all_symptoms.keys()):
        feature_name = f"{symptom_prefix}{slugify_label(sym)}"
        feature_cols.append(feature_name)
        df[feature_name] = 0.0

    # Populate features with weights
    for col in symptom_cols:
        vals = df[col].astype(str)
        for idx, raw in vals.items():
            key = raw.strip().lower()
            if not key:
                continue
            feature_name = f"{symptom_prefix}{slugify_label(key)}"
            if feature_name in df.columns:
                weight = symptom_severity_map.get(key, 1.0)
                df.at[idx, feature_name] = max(df.at[idx, feature_name], weight)

    # Aggregate total severity score
    if feature_cols:
        df["total_symptom_severity"] = df[feature_cols].sum(axis=1)
    else:
        df["total_symptom_severity"] = 0.0

    return df, feature_cols


def build_symptom_features_from_list(
    symptoms: List[str],
    symptom_severity_map: Dict[str, float],
    known_feature_cols: List[str],
    symptom_prefix: str = "symptom_",
) -> Dict[str, float]:
    """
    Build a feature dict for a user-provided list of symptoms.
    """
    features = {col: 0.0 for col in known_feature_cols}
    total = 0.0
    for s in symptoms:
        key = s.strip().lower()
        if not key:
            continue
        feature_name = f"{symptom_prefix}{slugify_label(key)}"
        if feature_name in features:
            weight = symptom_severity_map.get(key, 1.0)
            features[feature_name] = max(features[feature_name], weight)
            total += weight
    features["total_symptom_severity"] = total
    return features


def compute_lifestyle_score_row(
    bmi: float,
    smoking_level: float,
    alcohol_level: float,
    physical_activity: float,
    sleep_duration: float,
) -> float:
    """Compute a lifestyle risk score as a simple sum of components."""
    vals = [
        v if pd.notna(v) else 0.0
        for v in [smoking_level, alcohol_level, bmi, physical_activity, sleep_duration]
    ]
    return float(np.nansum(vals))


def map_smoking_status(value: str) -> float:
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    mapping = {
        "never smoked": 0.0,
        "unknown": 0.5,
        "formerly smoked": 1.0,
        "smokes": 2.0,
        "no": 0.0,
        "yes": 2.0,
        "non-smoker": 0.0,
        "smoker": 2.0,
    }
    return mapping.get(v, 1.0)


def map_alcohol_use(value: str) -> float:
    if pd.isna(value):
        return np.nan
    v = str(value).strip().lower()
    mapping = {
        "none": 0.0,
        "no": 0.0,
        "social": 1.0,
        "moderate": 1.0,
        "high": 2.0,
        "yes": 2.0,
    }
    return mapping.get(v, 1.0)


def map_physical_activity(value) -> float:
    if pd.isna(value):
        return np.nan
    try:
        return float(value)
    except ValueError:
        v = str(value).strip().lower()
        mapping = {"low": 0.5, "moderate": 1.0, "high": 1.5}
        return mapping.get(v, 1.0)


def build_lifestyle_score_column(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = standardize_columns(df)

    bmi_col = None
    for candidate in ["bmi", "bmi_category"]:
        if candidate in df.columns:
            bmi_col = candidate
            break

    smoking_col = None
    for candidate in ["smoking_status", "smoking"]:
        if candidate in df.columns:
            smoking_col = candidate
            break

    alcohol_col = None
    for candidate in ["alcohol", "alcohol_use"]:
        if candidate in df.columns:
            alcohol_col = candidate
            break

    pa_col = None
    for candidate in ["physical_activity_level", "physical_activity"]:
        if candidate in df.columns:
            pa_col = candidate
            break

    sleep_col = None
    for candidate in ["sleep_duration", "sleep_hours"]:
        if candidate in df.columns:
            sleep_col = candidate
            break

    bmi_vals = pd.to_numeric(df[bmi_col], errors="coerce") if bmi_col else np.nan
    smoking_vals = (
        df[smoking_col].map(map_smoking_status) if smoking_col else np.nan
    )
    alcohol_vals = (
        df[alcohol_col].map(map_alcohol_use) if alcohol_col else np.nan
    )
    pa_vals = df[pa_col].map(map_physical_activity) if pa_col else np.nan
    sleep_vals = (
        pd.to_numeric(df[sleep_col], errors="coerce") if sleep_col else np.nan
    )

    df["lifestyle_risk_score"] = [
        compute_lifestyle_score_row(
            bmi=bmi_vals[i] if not isinstance(bmi_vals, float) else bmi_vals,
            smoking_level=smoking_vals[i]
            if not isinstance(smoking_vals, float)
            else smoking_vals,
            alcohol_level=alcohol_vals[i]
            if not isinstance(alcohol_vals, float)
            else alcohol_vals,
            physical_activity=pa_vals[i] if not isinstance(pa_vals, float) else pa_vals,
            sleep_duration=sleep_vals[i]
            if not isinstance(sleep_vals, float)
            else sleep_vals,
        )
        for i in range(len(df))
    ]

    return df

