## Personalized Healthcare Recommendation System

This project builds an end-to-end personalized healthcare risk prediction and recommendation system using:

- **Python**
- **pandas / numpy**
- **scikit-learn (Pipeline + ColumnTransformer)**
- **XGBoost**
- **Streamlit**

The system:

- Loads and merges multiple healthcare-related datasets from `data/`.
- Cleans and standardizes features.
- Engineers lifestyle and symptom severity features.
- Trains multi-output classifiers (RandomForest and XGBoost) and selects the best model.
- Exposes a Streamlit UI for interactive disease risk prediction and recommendations.

### Project Structure

```text
Personalized_Healthcare_AI/
├── data/
├── preprocessing.py
├── train_model.py
├── predict.py
├── app.py
├── model.pkl          # created by train_model.py
├── processed_data.csv # created by train_model.py
├── requirements.txt
└── README.md
```

### Setup

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Train the models and create `model.pkl`**

```bash
python train_model.py
```

This script:

- Loads and merges all datasets from `data/`.
- Builds a clean preprocessing pipeline with `SimpleImputer`, `OneHotEncoder`, and `StandardScaler`.
- Trains:
  - `MultiOutputClassifier(RandomForestClassifier(n_estimators=200))`
  - `MultiOutputClassifier(XGBClassifier(...))`
- Compares validation accuracy and saves the best model to `model.pkl`.
- Saves the merged, processed dataset as `processed_data.csv`.

3. **Run the Streamlit application**

```bash
streamlit run app.py
```

Then open the URL printed by Streamlit (usually `http://localhost:8501`) in your browser.

### Streamlit UI

The app allows you to input:

- Age
- Gender
- BMI
- Smoking
- Alcohol
- Sleep Duration
- Physical Activity
- Symptoms (multi-select)

It returns:

- Top 3 predicted diseases/conditions with probabilities.
- Description of each condition.
- Up to 4 precautions for each condition.
- Diet advice and lifestyle recommendations.
- A bar chart of predicted probabilities.
- A feature-importance chart for model interpretability.

### Disclaimer

**This system is for educational purposes and not a medical diagnosis.**

