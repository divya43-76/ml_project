import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_FILENAME = "model.pkl"


def _root_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


@st.cache_resource(show_spinner=False)
def _safe_load_model_info(model_path: str):
    try:
        if not os.path.exists(model_path):
            return None, f"Model file not found at: {model_path}"
        obj = joblib.load(model_path)
        if not isinstance(obj, dict):
            return None, "Loaded model.pkl is not a dictionary payload."
        if obj.get("error"):
            return None, f"Model payload error: {obj.get('error')}"
        return obj, None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _extract_payload_fields(model_info: dict):
    # Training script currently saves `model_info` with key "pipeline".
    model = model_info.get("model") or model_info.get("pipeline")
    label_cols = model_info.get("label_cols") or []
    feature_columns = (
        model_info.get("feature_columns")
        or model_info.get("feature_cols")
        or model_info.get("feature_columns")
        or None
    )

    if not isinstance(label_cols, list):
        if isinstance(label_cols, (tuple, np.ndarray, pd.Index)):
            label_cols = list(label_cols)
        else:
            label_cols = []

    if feature_columns is not None and not isinstance(feature_columns, list):
        if isinstance(feature_columns, (tuple, np.ndarray, pd.Index)):
            feature_columns = list(feature_columns)
        else:
            feature_columns = None

    return model, label_cols, feature_columns


def _infer_feature_columns_from_model(model):
    # Best effort: sklearn estimators/pipelines set feature_names_in_ when fitted with DataFrame
    cols = getattr(model, "feature_names_in_", None)
    if cols is not None:
        try:
            return list(cols)
        except Exception:
            pass

    # Pipeline -> preprocessor may have feature_names_in_
    try:
        if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
            pre = model.named_steps["preprocessor"]
            cols = getattr(pre, "feature_names_in_", None)
            if cols is not None:
                return list(cols)
    except Exception:
        pass

    return None


def _align_to_feature_columns(df: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    df = df.copy()
    for c in feature_columns:
        if c not in df.columns:
            df[c] = 0
    df = df.drop(columns=[c for c in df.columns if c not in feature_columns], errors="ignore")
    return df.reindex(columns=feature_columns, fill_value=0)


def _prettify_label(label: str) -> str:
    s = str(label)
    if s.startswith("label_"):
        s = s[len("label_") :]
    s = s.replace("_", " ").strip()
    s = " ".join(w.capitalize() if w.isalpha() else w for w in s.split())
    return s


def _recommendations() -> dict:
    return {
        "Diabetes": "Maintain a balanced diet, stay physically active, and monitor blood glucose regularly.",
        "Hypertension": "Reduce sodium intake, exercise regularly, manage stress, and monitor blood pressure.",
        "Obesity": "Adopt a sustainable nutrition plan and increase daily activity; consider professional support.",
        "Stroke": "Control blood pressure, avoid smoking, limit alcohol, and prioritize heart-healthy habits.",
        "Sleep Apnea": "Consult a clinician for evaluation; weight management and sleep positioning may help.",
        "Insomnia": "Keep a consistent sleep schedule, reduce caffeine late day, and limit screens before bedtime.",
        "Heart attack": "Seek medical guidance for cardiovascular risk management; focus on diet, exercise, and smoking cessation.",
    }


def _positive_class_probabilities(model, X: pd.DataFrame, label_cols: list) -> dict:
    proba = model.predict_proba(X)

    if not isinstance(proba, list):
        raise ValueError("Expected predict_proba() to return a list (MultiOutputClassifier).")

    clf = None
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        clf = model.named_steps["clf"]

    out = {}
    n = min(len(proba), len(label_cols)) if label_cols else len(proba)

    for i in range(n):
        label = label_cols[i] if i < len(label_cols) else f"label_{i}"
        arr = np.asarray(proba[i])
        if arr.ndim != 2 or arr.shape[0] == 0:
            out[label] = 0.0
            continue

        row = arr[0]

        classes = None
        if clf is not None and hasattr(clf, "classes_") and i < len(clf.classes_):
            try:
                classes = np.asarray(clf.classes_[i])
            except Exception:
                classes = None

        p1 = None
        if classes is not None and row.size == classes.size and (classes == 1).any():
            p1 = float(row[int(np.where(classes == 1)[0][0])])
        elif row.size >= 2:
            p1 = float(row[-1])
        elif row.size == 1:
            # Single-class probability; treat as probability of "positive" if that class is 1 else 0
            if classes is not None and classes.size == 1 and int(classes[0]) == 1:
                p1 = float(row[0])
            else:
                p1 = 0.0
        else:
            p1 = 0.0

        out[label] = float(np.clip(p1, 0.0, 1.0))

    return out


def _build_user_input_df(
    age: float,
    bmi: float,
    smoking: str,
    alcohol: str,
    physical_activity: str,
    sleep_duration: float,
    stress_level: str,
) -> pd.DataFrame:
    # Map UI categorical selections to numeric to avoid mean-imputer errors
    yn_map = {"yes": 1, "no": 0}
    lvl_map = {"low": 0, "medium": 1, "high": 2}

    smoking_num = yn_map.get(str(smoking).strip().lower(), 0)
    alcohol_num = yn_map.get(str(alcohol).strip().lower(), 0)
    pa_num = lvl_map.get(str(physical_activity).strip().lower(), 0)
    stress_num = lvl_map.get(str(stress_level).strip().lower(), 0)

    # Use common column variants seen across merged datasets (numeric only)
    row = {
        "age": age,
        "bmi": bmi,
        "smoking": smoking_num,
        "smoking_status": smoking_num,
        "alcohol": alcohol_num,
        "physical_activity": pa_num,
        "physical_activity_level": pa_num,
        "exercise": pa_num,
        "sleep_duration": sleep_duration,
        "stress_level": stress_num,
    }

    input_df = pd.DataFrame([row])
    # Safety conversion: ensure fully numeric
    input_df = input_df.apply(pd.to_numeric, errors="coerce").fillna(0)
    return input_df


def _predict_top3(model, label_cols: list, X_raw: pd.DataFrame, feature_columns: list | None):
    X = X_raw.copy()
    if feature_columns:
        X = _align_to_feature_columns(X, feature_columns)

    probs = _positive_class_probabilities(model, X, label_cols)
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[:3]


def main():
    st.set_page_config(page_title="Personalized Healthcare Recommendation System", layout="wide")
    st.title("Personalized Healthcare Recommendation System")

    model_path = os.path.join(_root_dir(), MODEL_FILENAME)
    model_info, load_err = _safe_load_model_info(model_path)

    if load_err:
        st.error(load_err)
        st.stop()

    model, label_cols, feature_columns = _extract_payload_fields(model_info)
    if model is None:
        st.error("Model object not found in model.pkl (expected model_info['model'] or model_info['pipeline']).")
        st.stop()
    if not label_cols:
        st.error("No label columns found in model.pkl (model_info['label_cols'] is empty).")
        st.stop()

    if feature_columns is None:
        feature_columns = _infer_feature_columns_from_model(model)

    st.subheader("Enter Patient Information")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age", min_value=0.0, max_value=120.0, value=40.0, step=1.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0, step=0.1)
    with c2:
        smoking = st.selectbox("Smoking", ["No", "Yes"], index=0)
        alcohol = st.selectbox("Alcohol", ["No", "Yes"], index=0)
        physical_activity = st.selectbox("Physical Activity", ["Low", "Medium", "High"], index=1)
    with c3:
        sleep_duration = st.number_input("Sleep Duration (hours)", min_value=0.0, max_value=24.0, value=7.0, step=0.5)
        stress_level = st.selectbox("Stress Level", ["Low", "Medium", "High"], index=1)

    st.write("")
    if st.button("Predict", type="primary", use_container_width=True):
        X_raw = _build_user_input_df(
            age=age,
            bmi=bmi,
            smoking=smoking,
            alcohol=alcohol,
            physical_activity=physical_activity,
            sleep_duration=sleep_duration,
            stress_level=stress_level,
        )

        recs = _recommendations()

        tried_retry = False
        while True:
            try:
                top3 = _predict_top3(model, label_cols, X_raw, feature_columns)
                break
            except Exception as e:
                st.error(f"Prediction error: {type(e).__name__}: {e}")
                if tried_retry:
                    st.stop()
                tried_retry = True

                # Retry once with a more aggressive alignment attempt
                if feature_columns is None:
                    feature_columns = _infer_feature_columns_from_model(model)
                if feature_columns is not None:
                    X_raw = _align_to_feature_columns(X_raw, feature_columns)
                continue

        st.subheader("Top 3 Predicted Diseases")
        if not top3:
            st.info("No predictions available.")
        else:
            for i, (label, p) in enumerate(top3):
                disease = _prettify_label(label)
                prob_pct = round(float(p) * 100.0, 2)

                recommendation = recs.get(disease, "Consult a doctor for personalized guidance.")

                if i == 0:
                    st.success(f"{disease} — {prob_pct:.2f}%")
                else:
                    st.info(f"{disease} — {prob_pct:.2f}%")

                st.write(recommendation)
                st.divider()

    st.markdown(
        "_This is an AI prediction system. Consult a medical professional for diagnosis._"
    )


if __name__ == "__main__":
    main()

