import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# 1. Dashboard title
st.title("WHO Life Expectancy Dashboard")

# 2. Load dataset
df = pd.read_csv("/Users/shailybilaiya/Desktop/Shaily_Bilaiya_050/Life Expectancy Data.csv")

# 3. Load trained model
model = joblib.load("/Users/shailybilaiya/Desktop/Shaily_Bilaiya_050/life_expectancy_model.pkl")

# 4. Dataset information
st.header("Dataset Information")

st.write("Total Rows:", df.shape[0])
st.write("Total Columns:", df.shape[1])

# 5. Show dataset
st.header("Dataset Preview")

st.dataframe(df.head(20))


# 7. Country selection
st.header("Prediction")

country = st.selectbox(
    "Choose Country",
    sorted(df["Country"].unique())
)

year = st.selectbox(
    "Choose Year",
    sorted(df["Year"].unique())
)

# 8. Get country and year data
data = df[
    (df["Country"] == country) &
    (df["Year"] == year)
]

# 9. Predict life expectancy
if st.button("Predict"):

    if data.empty:
        st.warning("Data not found")

    else:

        X = data.drop(
            columns=["Life expectancy"]
        )

        prediction = model.predict(X)

        st.success(
            "Predicted Life Expectancy: "
            + str(round(prediction[0], 2))
        )







