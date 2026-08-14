"""
Housing Price Prediction - Streamlit App
Covers: preprocessing, model training, hyperparameter tuning results,
SHAP explainability, and a live prediction form.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import shap

st.set_page_config(page_title="Housing Price Prediction", layout="wide")

DATA_PATH = "House Price Prediction Dataset.csv"

# Best hyperparameters found earlier via RandomizedSearchCV (precomputed offline,
# so the deployed app doesn't have to re-run a slow search on every restart).
BEST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 5,
    "min_samples_split": 5,
    "min_samples_leaf": 1,
    "max_features": "log2",
    "random_state": 42,
}


@st.cache_data
def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()
    # No missing values in this dataset, but this keeps the app safe if the
    # CSV is swapped for one that does have gaps.
    df = df.fillna(df.median(numeric_only=True))
    return df


@st.cache_data
def prepare_features(df):
    df_model = pd.get_dummies(df, columns=["Location", "Condition"], drop_first=True)
    df_model["Garage_encoded"] = (df_model["Garage"] == "Yes").astype(int)
    feature_cols = [c for c in df_model.columns if c not in ["Id", "Price", "Garage"]]
    X = df_model[feature_cols]
    y = df_model["Price"]
    return X, y, feature_cols


@st.cache_resource
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    baseline = RandomForestRegressor(random_state=42)
    baseline.fit(X_train, y_train)

    tuned = RandomForestRegressor(**BEST_PARAMS)
    tuned.fit(X_train, y_train)

    def evaluate(model):
        pred = model.predict(X_test)
        return {
            "R2": r2_score(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        }

    return baseline, tuned, X_train, X_test, y_train, y_test, evaluate(baseline), evaluate(tuned)


@st.cache_resource
def get_shap_values(_model, X_test):
    explainer = shap.TreeExplainer(_model)
    shap_values = explainer.shap_values(X_test)
    return shap_values


# -------------------------------------------------
# App layout
# -------------------------------------------------
st.title("🏠 Housing Price Prediction")
st.caption("End-to-end demo: preprocessing → model training → hyperparameter tuning → SHAP explainability → live prediction")

df = load_and_clean_data()
X, y, feature_cols = prepare_features(df)
baseline_model, tuned_model, X_train, X_test, y_train, y_test, baseline_metrics, tuned_metrics = train_models(X, y)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "📈 Model Performance", "🔍 SHAP Explainability", "🔮 Predict"])

with tab1:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.select_dtypes(include=np.number).drop(columns=["Id"]).corr(),
                annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)

with tab2:
    st.subheader("Before vs After Hyperparameter Tuning")
    comp = pd.DataFrame({
        "Metric": ["R2 Score", "MAE", "RMSE"],
        "Before Tuning": [baseline_metrics["R2"], baseline_metrics["MAE"], baseline_metrics["RMSE"]],
        "After Tuning": [tuned_metrics["R2"], tuned_metrics["MAE"], tuned_metrics["RMSE"]],
    })
    st.dataframe(comp.style.format({"Before Tuning": "{:.2f}", "After Tuning": "{:.2f}"}))

    st.markdown(
        "**What tuning changed:** the tuned Random Forest (found via RandomizedSearchCV) "
        "reduced both MAE and RMSE compared to the default model, and moved R² closer to zero. "
        "The improvement is modest because Price in this dataset has a weak relationship with "
        "the available features."
    )

with tab3:
    st.subheader("SHAP Feature Importance")
    shap_values = get_shap_values(tuned_model, X_test)

    fig1, ax1 = plt.subplots()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    shap.summary_plot(shap_values, X_test, show=False)
    st.pyplot(fig2)

    st.markdown(
        "**What this tells us:** SHAP shows which features the tuned model relies on most "
        "when predicting price. Floors, Bathrooms, and Area have the largest average impact, "
        "meaning the model leans on size and quality-related features, even though its overall "
        "accuracy is still limited by the dataset."
    )

with tab4:
    st.subheader("Try a Prediction")
    col1, col2, col3 = st.columns(3)
    area = col1.number_input("Area (sq ft)", 300, 6000, 1500)
    bedrooms = col1.slider("Bedrooms", 1, 6, 3)
    bathrooms = col2.slider("Bathrooms", 1, 4, 2)
    floors = col2.slider("Floors", 1, 3, 1)
    year_built = col3.number_input("Year Built", 1900, 2026, 2000)
    garage = col3.selectbox("Garage", ["Yes", "No"])
    location = col1.selectbox("Location", sorted(df["Location"].unique()))
    condition = col2.selectbox("Condition", sorted(df["Condition"].unique()))

    if st.button("Predict Price"):
        input_row = {c: 0 for c in feature_cols}
        input_row["Area"] = area
        input_row["Bedrooms"] = bedrooms
        input_row["Bathrooms"] = bathrooms
        input_row["Floors"] = floors
        input_row["YearBuilt"] = year_built
        input_row["Garage_encoded"] = 1 if garage == "Yes" else 0

        loc_col = f"Location_{location}"
        if loc_col in input_row:
            input_row[loc_col] = 1
        cond_col = f"Condition_{condition}"
        if cond_col in input_row:
            input_row[cond_col] = 1

        input_df = pd.DataFrame([input_row])[feature_cols]
        prediction = tuned_model.predict(input_df)[0]
        st.success(f"Predicted Price: ${prediction:,.0f}")
