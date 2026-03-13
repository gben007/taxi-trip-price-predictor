from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


st.set_page_config(page_title="Taxi Trip Price Predictor", page_icon="🚕", layout="wide")

DEFAULT_DATASET = Path("/Users/gauravbeniwal/Downloads/Polynomial Regression/taxi_trip_pricing.csv")
TARGET_COLUMN = "Trip_Price"


@st.cache_data
def load_dataset(uploaded_file_bytes: bytes | None) -> pd.DataFrame:
    if uploaded_file_bytes is not None:
        return pd.read_csv(pd.io.common.BytesIO(uploaded_file_bytes))
    if DEFAULT_DATASET.exists():
        return pd.read_csv(DEFAULT_DATASET)
    raise FileNotFoundError("Dataset not found. Upload taxi_trip_pricing.csv to continue.")


@st.cache_resource
def train_models(df: pd.DataFrame) -> dict:
    data = df.copy()

    numerical_cols = data.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = data.select_dtypes(include=["object"]).columns.tolist()

    numeric_impute = {}
    for col in numerical_cols:
        median_value = data[col].median()
        data[col] = data[col].fillna(median_value)
        numeric_impute[col] = float(median_value)

    categorical_impute = {}
    for col in categorical_cols:
        mode_value = data[col].mode()[0]
        data[col] = data[col].fillna(mode_value)
        categorical_impute[col] = str(mode_value)

    target_median = float(data[TARGET_COLUMN].median())
    data[TARGET_COLUMN] = data[TARGET_COLUMN].fillna(target_median)

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]
    X_encoded = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    linear_model = LinearRegression()
    linear_model.fit(X_train_scaled, y_train)
    linear_predictions = linear_model.predict(X_test_scaled)

    polynomial = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = polynomial.fit_transform(X_train_scaled)
    X_test_poly = polynomial.transform(X_test_scaled)

    polynomial_model = LinearRegression()
    polynomial_model.fit(X_train_poly, y_train)
    polynomial_predictions = polynomial_model.predict(X_test_poly)
    train_predictions = polynomial_model.predict(X_train_poly)

    metrics = {
        "linear_mse": float(mean_squared_error(y_test, linear_predictions)),
        "linear_r2": float(r2_score(y_test, linear_predictions)),
        "poly_mse": float(mean_squared_error(y_test, polynomial_predictions)),
        "poly_r2": float(r2_score(y_test, polynomial_predictions)),
        "poly_train_mse": float(mean_squared_error(y_train, train_predictions)),
        "poly_train_r2": float(r2_score(y_train, train_predictions)),
    }

    category_options = {
        col: sorted(data[col].dropna().astype(str).unique().tolist()) for col in categorical_cols
    }

    feature_defaults = {
        "Trip_Distance_km": numeric_impute.get("Trip_Distance_km", 0.0),
        "Passenger_Count": numeric_impute.get("Passenger_Count", 1.0),
        "Base_Fare": numeric_impute.get("Base_Fare", 0.0),
        "Per_Km_Rate": numeric_impute.get("Per_Km_Rate", 0.0),
        "Per_Minute_Rate": numeric_impute.get("Per_Minute_Rate", 0.0),
        "Trip_Duration_Minutes": numeric_impute.get("Trip_Duration_Minutes", 0.0),
    }

    return {
        "clean_data": data,
        "linear_model": linear_model,
        "polynomial_model": polynomial_model,
        "polynomial": polynomial,
        "scaler": scaler,
        "training_columns": X_train.columns.tolist(),
        "numeric_impute": numeric_impute,
        "categorical_impute": categorical_impute,
        "target_median": target_median,
        "metrics": metrics,
        "category_options": category_options,
        "feature_defaults": feature_defaults,
    }


def prepare_input_frame(user_input: dict, artifacts: dict) -> pd.DataFrame:
    input_df = pd.DataFrame([user_input])
    encoded_input = pd.get_dummies(input_df, drop_first=True)
    encoded_input = encoded_input.reindex(columns=artifacts["training_columns"], fill_value=0)
    return encoded_input


st.title("Taxi Trip Price Prediction UI")
st.caption("Streamlit interface for your notebook's linear and polynomial regression models.")

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload taxi_trip_pricing.csv", type=["csv"])
    if uploaded_file is None and DEFAULT_DATASET.exists():
        st.info(f"Using default dataset:\n{DEFAULT_DATASET}")
    elif uploaded_file is None:
        st.warning("No default dataset found. Upload the CSV file to continue.")

try:
    dataset = load_dataset(uploaded_file.getvalue() if uploaded_file else None)
except Exception as exc:
    st.error(str(exc))
    st.stop()

artifacts = train_models(dataset)
metrics = artifacts["metrics"]

overview_col, metrics_col = st.columns([1.2, 1])

with overview_col:
    st.subheader("Dataset Preview")
    st.dataframe(dataset.head(10), use_container_width=True)
    st.write(f"Rows: `{dataset.shape[0]}`")
    st.write(f"Columns: `{dataset.shape[1]}`")

with metrics_col:
    st.subheader("Model Performance")
    st.metric("Linear Regression R²", f"{metrics['linear_r2']:.4f}")
    st.metric("Linear Regression MSE", f"{metrics['linear_mse']:.2f}")
    st.metric("Polynomial Regression R²", f"{metrics['poly_r2']:.4f}")
    st.metric("Polynomial Regression MSE", f"{metrics['poly_mse']:.2f}")
    st.metric("Polynomial Train R²", f"{metrics['poly_train_r2']:.4f}")
    st.metric("Polynomial Train MSE", f"{metrics['poly_train_mse']:.2f}")

st.subheader("Predict Trip Price")

options = artifacts["category_options"]
defaults = artifacts["feature_defaults"]

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        trip_distance = st.number_input(
            "Trip Distance (km)", min_value=0.0, value=float(defaults["Trip_Distance_km"]), step=0.1
        )
        time_of_day = st.selectbox("Time of Day", options["Time_of_Day"])
        day_of_week = st.selectbox("Day of Week", options["Day_of_Week"])
        passenger_count = st.number_input(
            "Passenger Count",
            min_value=1,
            value=max(1, int(round(defaults["Passenger_Count"]))),
            step=1,
        )
        traffic_conditions = st.selectbox("Traffic Conditions", options["Traffic_Conditions"])

    with col2:
        weather = st.selectbox("Weather", options["Weather"])
        base_fare = st.number_input(
            "Base Fare", min_value=0.0, value=float(defaults["Base_Fare"]), step=0.1
        )
        per_km_rate = st.number_input(
            "Per Km Rate", min_value=0.0, value=float(defaults["Per_Km_Rate"]), step=0.01
        )
        per_minute_rate = st.number_input(
            "Per Minute Rate", min_value=0.0, value=float(defaults["Per_Minute_Rate"]), step=0.01
        )
        trip_duration = st.number_input(
            "Trip Duration (minutes)",
            min_value=0.0,
            value=float(defaults["Trip_Duration_Minutes"]),
            step=0.1,
        )

    submitted = st.form_submit_button("Predict Price")

if submitted:
    user_input = {
        "Trip_Distance_km": float(trip_distance),
        "Time_of_Day": time_of_day,
        "Day_of_Week": day_of_week,
        "Passenger_Count": float(passenger_count),
        "Traffic_Conditions": traffic_conditions,
        "Weather": weather,
        "Base_Fare": float(base_fare),
        "Per_Km_Rate": float(per_km_rate),
        "Per_Minute_Rate": float(per_minute_rate),
        "Trip_Duration_Minutes": float(trip_duration),
    }

    prepared_input = prepare_input_frame(user_input, artifacts)
    scaled_input = artifacts["scaler"].transform(prepared_input)
    poly_input = artifacts["polynomial"].transform(scaled_input)

    linear_prediction = artifacts["linear_model"].predict(scaled_input)[0]
    polynomial_prediction = artifacts["polynomial_model"].predict(poly_input)[0]

    result_col1, result_col2 = st.columns(2)
    with result_col1:
        st.success(f"Predicted price (Polynomial): {polynomial_prediction:.2f}")
    with result_col2:
        st.info(f"Baseline prediction (Linear): {linear_prediction:.2f}")

    st.subheader("Submitted Input")
    st.json(user_input)
