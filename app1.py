import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------
# Load Model and Dataset
# -----------------------------
model = joblib.load("demand_forecast_model.pkl", mmap_mode="r")
data = pd.read_csv("train.csv")
data["date"] = pd.to_datetime(data["date"])

st.title("📊 Retail Demand Forecasting Dashboard")
st.write("Predict product demand using Random Forest Model")

# -----------------------------
# User Inputs
# -----------------------------
store = st.selectbox("Select Store", sorted(data["store"].unique()))
item = st.selectbox("Select Item", sorted(data["item"].unique()))

date = st.date_input("Select Date")
date = pd.to_datetime(date)

# -----------------------------
# Get Previous Sales Automatically
# -----------------------------
filtered = data[(data["store"] == store) & (data["item"] == item)]
filtered = filtered.sort_values("date")

previous_data = filtered[filtered["date"] < date]

if len(previous_data) < 30:
    st.warning("Not enough historical data to calculate lag values")
else:

    lag_1 = previous_data["sales"].iloc[-1]
    lag_7 = previous_data["sales"].iloc[-7]
    lag_30 = previous_data["sales"].iloc[-30]

    rolling_7 = previous_data["sales"].tail(7).mean()
    rolling_30 = previous_data["sales"].tail(30).mean()

    # Date features
    year = date.year
    month = date.month
    day = date.day
    weekday = date.weekday()
    weekofyear = date.isocalendar()[1]
    is_weekend = 1 if weekday in [5,6] else 0

    # -----------------------------
    # Prediction
    # -----------------------------
    if st.button("Predict Demand"):

        input_data = pd.DataFrame({
            "store":[store],
            "item":[item],
            "year":[year],
            "month":[month],
            "day":[day],
            "weekday":[weekday],
            "weekofyear":[weekofyear],
            "is_weekend":[is_weekend],
            "lag_1":[lag_1],
            "lag_7":[lag_7],
            "lag_30":[lag_30],
            "rolling_7":[rolling_7],
            "rolling_30":[rolling_30]
        })

        prediction = model.predict(input_data)

        prediction_value = round(prediction[0],2)

        # Convert units to words
        if prediction_value < 10:
            demand_level = "Very Low Demand"
        elif prediction_value < 20:
            demand_level = "Low Demand"
        elif prediction_value < 35:
            demand_level = "Medium Demand"
        else:
            demand_level = "High Demand"

        st.success(f"📦 Predicted Demand: {prediction_value} units")

        st.info(f"📊 Demand Level: {demand_level}")
        # -----------------------------
        # Real 30 Day Forecast
        # -----------------------------
        future_predictions = []
        future_dates = []

        lag1 = lag_1
        lag7 = lag_7
        lag30 = lag_30
        roll7 = rolling_7
        roll30 = rolling_30

        current_date = date

        for i in range(30):

            current_date = current_date + pd.Timedelta(days=1)

            year = current_date.year
            month = current_date.month
            day = current_date.day
            weekday = current_date.weekday()
            weekofyear = current_date.isocalendar()[1]
            is_weekend = 1 if weekday in [5,6] else 0

            future_input = pd.DataFrame({
                "store":[store],
                "item":[item],
                "year":[year],
                "month":[month],
                "day":[day],
                "weekday":[weekday],
                "weekofyear":[weekofyear],
                "is_weekend":[is_weekend],
                "lag_1":[lag1],
                "lag_7":[lag7],
                "lag_30":[lag30],
                "rolling_7":[roll7],
                "rolling_30":[roll30]
            })

            pred = model.predict(future_input)[0]

            future_predictions.append(pred)
            future_dates.append(current_date)

            # update lag values
            lag30 = lag7
            lag7 = lag1
            lag1 = pred

            # update rolling averages
            roll7 = (roll7*6 + pred)/7
            roll30 = (roll30*29 + pred)/30

        # -----------------------------
        # Forecast Graph
        # -----------------------------
        fig, ax = plt.subplots()

        ax.plot(future_dates, future_predictions, marker="o")

        ax.set_title("🔮 30 Day Demand Forecast")
        ax.set_xlabel("Date")
        ax.set_ylabel("Predicted Sales")

        plt.xticks(rotation=45)

        st.pyplot(fig)