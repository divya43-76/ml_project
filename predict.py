"""
Prediction and recommendation utilities for the Personalized Healthcare system.

This module is imported both by the Streamlit app and can be used directly
for programmatic predictions.
"""

import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from preprocessing import DATA_DIR, slugify_label, standardize_columns


def load_model_artifact(model_path: str) -> Dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"{model_path} not found. Please run 'python train_model.py' first."
        )
    return joblib.load(model_path)


def load_metadata() -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, str]]:
    """
    Load description, precautions and diet mappings as dictionaries keyed by
    a slugified disease name.
    """
    desc_path = os.path.join(DATA_DIR, "symptom_Description.csv")
    prec_path = os.path.join(DATA_DIR, "symptom_precaution.csv")

    desc_df = standardize_columns(pd.read_csv(desc_path))
    prec_df = standardize_columns(pd.read_csv(prec_path))

    # Description mapping
    desc_df["key"] = desc_df["disease"].astype(str).map(slugify_label)
    description_map: Dict[str, str] = dict(
        zip(desc_df["key"], desc_df["description"].astype(str))
    )

    # Precaution mapping
    prec_df["key"] = prec_df["disease"].astype(str).map(slugify_label)
    prec_cols = [c for c in prec_df.columns if c.startswith("precaution_")]
    prec_dict: Dict[str, List[str]] = {}
    if prec_cols:
        values = (
            prec_df[["key"] + prec_cols]
            .set_index("key")
            .apply(
                lambda row: [
                    str(v).strip()
                    for v in row.values
                    if isinstance(v, str) and v.strip()
                ],
                axis=1,
            )
        )
        prec_dict = values.to_dict()

    # Diet mapping (rule-based)
    diet_map: Dict[str, str] = {
        "diabetes": "Focus on low-glycemic foods, high fiber, lean proteins, and avoid sugary drinks.",
        "hypertension": "Reduce salt and processed foods; prioritize fruits, vegetables, and whole grains.",
        "obesity": "Adopt a calorie-controlled, nutrient-dense diet rich in vegetables and lean proteins.",
        "stroke": "Use a heart-healthy pattern: low saturated fat, high in fruits, vegetables, and whole grains.",
        "asthma": "Avoid known food triggers, maintain balanced meals, and stay hydrated.",
        "sleep_apnea": "Avoid alcohol/heavy meals before bed and maintain a healthy weight.",
        "insomnia": "Favor light evening meals, avoid caffeine and sugar in late hours.",
    }

    return description_map, prec_dict, diet_map


def build_input_dataframe(
    model_artifact: Dict,
    features: Dict[str, object],
) -> pd.DataFrame:
    """
    Build a single-row DataFrame aligned with the model's feature columns.
    """
    feature_cols: List[str] = model_artifact["feature_cols"]
    base = {col: np.nan for col in feature_cols}
    base.update(features)
    df = pd.DataFrame([base])
    df = df[feature_cols]
    return df


def predict_top_k(
    model_artifact: Dict,
    X_row: pd.DataFrame,
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """
    Use predict_proba on the multi-output classifier and return the top-k
    diseases/conditions and their probabilities.
    """
    model = model_artifact["model"]
    label_cols: List[str] = model_artifact["label_cols"]

    probas_multi = model.predict_proba(X_row)

    disease_probs: Dict[str, float] = {}
    for col, proba in zip(label_cols, probas_multi):
        # multioutput returns list of [n_samples, 2] arrays; we take P(class=1)
        positive_prob = float(proba[0][1])
        raw_name = col.replace("label_", "")
        disease_probs[raw_name] = positive_prob

    sorted_pairs = sorted(
        disease_probs.items(), key=lambda kv: kv[1], reverse=True
    )
    return sorted_pairs[:top_k]


def enrich_with_recommendations(
    predictions: List[Tuple[str, float]],
    description_map: Dict[str, str],
    precautions_map: Dict[str, List[str]],
    diet_map: Dict[str, str],
) -> List[Dict[str, object]]:
    """
    Attach description, precautions and diet advice for each predicted disease.
    """
    enriched: List[Dict[str, object]] = []
    for raw_name, prob in predictions:
        key = slugify_label(raw_name)
        display_name = raw_name.replace("_", " ").title()
        description = description_map.get(
            key, "No description available for this condition."
        )
        precautions = precautions_map.get(key, [])
        diet = diet_map.get(
            key,
            "Maintain a balanced diet rich in vegetables, fruits, whole grains, and lean proteins.",
        )
        enriched.append(
            {
                "name": display_name,
                "raw_key": raw_name,
                "probability": prob,
                "description": description,
                "precautions": precautions[:4],
                "diet": diet,
            }
        )
    return enriched


def lifestyle_recommendation(
    bmi: float,
    smoking: str,
    alcohol: str,
    physical_activity: str,
    sleep_duration: float,
) -> str:
    """Simple rule-based lifestyle advice based on key risk factors."""
    recs: List[str] = []
    if bmi and bmi >= 25:
        recs.append(
            "Consider weight management with a combination of balanced diet and regular exercise."
        )
    if smoking.lower() in {"yes", "smoker", "smokes"}:
        recs.append("Consider a structured smoking cessation program or counseling.")
    if alcohol.lower() in {"high", "yes"}:
        recs.append(
            "Reduce alcohol intake and discuss safe limits with a healthcare professional."
        )
    try:
        pa_val = float(physical_activity)
        if pa_val < 30:
            recs.append(
                "Aim for at least 30 minutes of moderate physical activity on most days."
            )
    except ValueError:
        if physical_activity.lower() == "low":
            recs.append(
                "Gradually increase your daily activity level with walking or light exercise."
            )
    if sleep_duration < 7:
        recs.append(
            "Work on sleep hygiene and aim for 7–9 hours of quality sleep per night."
        )
    if not recs:
        recs.append(
            "Maintain your current healthy lifestyle habits and continue regular check-ups."
        )
    return " ".join(recs)

