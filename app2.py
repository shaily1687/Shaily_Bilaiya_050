from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="WHO Life Expectancy Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Life Expectancy Data.csv"
MODEL_PATH = BASE_DIR / "life_expectancy_model.pkl"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


st.title("WHO Life Expectancy Dashboard")

# Validate required files before reading
missing_files = [str(p.name) for p in (DATA_PATH, MODEL_PATH) if not p.exists()]
if missing_files:
    st.error(
        "Missing required file(s) next to app.py: "
        + ", ".join(missing_files)
        + ". Commit them to your GitHub repository and redeploy."
    )
    st.stop()

df = load_data(DATA_PATH)
model = load_model(MODEL_PATH)

# Dataset information
st.header("Dataset Information")
col1, col2 = st.columns(2)
col1.metric("Total Rows", df.shape[0])
col2.metric("Total Columns", df.shape[1])

# Dataset preview
st.header("Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)

# Prediction
st.header("Prediction")
countries = sorted(df["Country"].dropna().unique())
country = st.selectbox("Choose Country", countries)

available_years = sorted(
    df.loc[df["Country"] == country, "Year"].dropna().unique()
)
year = st.selectbox("Choose Year", available_years)

data = df[(df["Country"] == country) & (df["Year"] == year)]

if st.button("Predict"):
    if data.empty:
        st.warning("Data not found for the selected country and year.")
    else:
        drop_cols = [c for c in ["Life expectancy"] if c in data.columns]
        X = data.drop(columns=drop_cols)

        # Align feature columns if the trained model exposes feature_names_in_
        if hasattr(model, "feature_names_in_"):
            X = X.reindex(columns=model.feature_names_in_)

        try:
            prediction = model.predict(X)
            st.success(f"Predicted Life Expectancy: {prediction[0]:.2f}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
