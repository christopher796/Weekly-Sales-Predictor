import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="Weekly Sales Forecast",
    page_icon="📈",
    layout="centered"
)

st.title("📈 Weekly Sales Forecast")
st.write("Predict future weekly sales based on historical data.")

# ----------------------------------
# LOAD MODEL & DATA
# ----------------------------------
model = joblib.load("model.pkl")
raw_data = pd.read_csv("retail_sales_dataset.csv")

raw_data["Date"] = pd.to_datetime(raw_data["Date"])

# Aggregate weekly sales
data = (
    raw_data
    .set_index("Date")
    .resample("W")["Total Amount"]
    .sum()
    .reset_index()
)

# ----------------------------------
# FEATURE ENGINEERING FUNCTION
# ----------------------------------
def create_features(df):
    df = df.copy()
    
    # Create lag features
    for lag in [1, 2, 3, 4, 8, 12]:
        df[f"lag_{lag}"] = df["Total Amount"].shift(lag)
    
    # Calendar features
    df["month"] = df["Date"].dt.month
    
    return df.dropna()

# Prepare features
feature_data = create_features(data)
latest_row = feature_data.iloc[-1]

# ----------------------------------
# USER INPUT
# ----------------------------------
weeks_ahead = st.slider(
    "How many weeks ahead do you want to predict?",
    min_value=1,
    max_value=8,
    value=1
)

# ----------------------------------
# FORECASTING LOGIC
# ----------------------------------
def forecast_sales(model, last_row, steps):
    predictions = []
    current_row = last_row.copy()
    
    for i in range(steps):
        X = np.array([
            current_row["lag_1"],
            current_row["lag_2"],
            current_row["lag_3"],
            current_row["lag_4"],
            current_row["lag_8"],
            current_row["lag_12"],
            current_row["month"]
        ]).reshape(1, -1)
        
        pred = model.predict(X)[0]
        predictions.append(pred)
        
        # Update lags for next iteration
        current_row["lag_12"] = current_row["lag_8"]
        current_row["lag_8"] = current_row["lag_4"]
        current_row["lag_4"] = current_row["lag_3"]
        current_row["lag_3"] = current_row["lag_2"]
        current_row["lag_2"] = current_row["lag_1"]
        current_row["lag_1"] = pred
    
    return predictions

# ----------------------------------
# BUTTON ACTION
# ----------------------------------
if st.button("🔮 Predict Sales"):
    preds = forecast_sales(model, latest_row, weeks_ahead)

    st.subheader("📊 Sales Forecast")

    for i, value in enumerate(preds, 1):
        st.write(f"Week +{i}: **{value:,.2f}**")

    st.success("Prediction completed successfully!")

# ----------------------------------
# FOOTER
# ----------------------------------
st.caption("⚠️ Predictions are estimates based on historical trends.")