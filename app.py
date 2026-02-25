import streamlit as st
import pandas as pd
from datetime import datetime
import plotly.graph_objects as go
import os
import yfinance as yf

import data_processing
import model_training
import prediction


st.set_page_config(page_title="Stock Predictor", layout="wide")

st.title("📈 Stock Price Prediction")
st.subheader("🚀 Deep Learning LSTM Model for Future Price Forecasting")

st.warning("""
⚠ Disclaimer:
This project is built for educational purposes only.
The model is NOT suitable for real-life trading or financial decisions.
Stock markets are highly unpredictable.
""")

st.markdown("""
### 📘 About This Model
- Uses LSTM (Long Short-Term Memory)
- Trained on historical stock data
- Predicts next 7 days prices
- Uses RMSE & MAE for performance evaluation
""")

st.sidebar.header("⚙ Settings")

stock_dict = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corp.",
    "GOOGL": "Alphabet Inc.",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc.",
    "META": "Meta Platforms Inc.",
    "NVDA": "NVIDIA Corp.",
    "NFLX": "Netflix Inc.",
    "ADBE": "Adobe Inc.",
    "INTC": "Intel Corp.",
    "AMD": "Advanced Micro Devices",
    "ORCL": "Oracle Corp.",
    "IBM": "IBM Corp.",
    "CRM": "Salesforce Inc.",
    "UBER": "Uber Technologies",
    "PYPL": "PayPal Holdings",
    "SHOP": "Shopify Inc.",
    "BABA": "Alibaba Group",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys Ltd",
    "RELIANCE.NS": "Reliance Industries",
    "HDFCBANK.NS": "HDFC Bank",
    "ICICIBANK.NS": "ICICI Bank",
    "SBIN.NS": "State Bank of India",
    "ITC.NS": "ITC Ltd",
    "LT.NS": "Larsen & Toubro",
    "WIPRO.NS": "Wipro Ltd",
    "BAJFINANCE.NS": "Bajaj Finance",
    "MARUTI.NS": "Maruti Suzuki",
    "TATAMOTORS.NS": "Tata Motors"
}

stock_options = [f"{k} ({v})" for k, v in stock_dict.items()]

selected_display = st.sidebar.multiselect(
    "📌 Select Stocks (Multiple selection available)",
    stock_options,
    default=[stock_options[0]]
)

start_date = st.sidebar.date_input(
    "📅 Start Date",
    value=pd.to_datetime("2020-01-01")
)

end_date = st.sidebar.date_input(
    "📅 End Date",
    value=datetime.today().date()
)

time_step = st.sidebar.slider("⏳ Time Step (Days)", 60, 120, 90)

model_option = st.sidebar.radio(
    "🧠 Model Mode",
    ["Load Saved Model (Fast)", "Train New Model (Slow)"]
)

run_button = st.sidebar.button("🚀 Run Prediction")


# MODEL STORAGE STATUS
for display in selected_display:
    ticker = display.split(" ")[0]
    model_path = f"models/{ticker}_model.h5"

    if os.path.exists(model_path):
        trained_date = datetime.fromtimestamp(os.path.getmtime(model_path))
        st.sidebar.success(f"✅ {ticker} model stored")
        st.sidebar.caption(f"Last updated: {trained_date}")
    else:
        st.sidebar.warning(f"⚠ {ticker} model not found")


# RUN
if run_button:

    for display in selected_display:

        ticker = display.split(" ")[0]
        st.header(f"📊 {display}")

        # Live price
        ticker_data = yf.Ticker(ticker)
        live_data = ticker_data.history(period="2d")

        if not live_data.empty:
            current_price = live_data["Close"].iloc[-1]
            st.metric("💰 Current Live Price", f"${current_price:.2f}")

        # Download data
        data = data_processing.download_data(ticker, start_date, end_date)

        if data.empty:
            st.error("No data available for selected date range.")
            st.stop()

        scaled_data, train_data, test_data, scaler = data_processing.preprocess_data(data, time_step)

        X_train, y_train = data_processing.create_sequences(train_data, time_step)
        X_test, y_test = data_processing.create_sequences(test_data, time_step)

        model_path = f"models/{ticker}_model.h5"

        with st.spinner("Training / Loading Model..."):
            model, trained_date, retrained = model_training.load_or_train(
                model_path,
                model_option,
                X_train, y_train,
                X_test, y_test,
                (time_step, scaled_data.shape[1])
            )

        if retrained:
            st.success(f"Model trained on: {trained_date}")
        else:
            st.info(f"Model last updated: {trained_date}")

        real_prices, predictions_values, rmse, mae = prediction.evaluate_model(
            model, X_test, y_test, scaler, scaled_data
        )

        st.subheader("📊 Model Performance")

        col1, col2 = st.columns(2)
        col1.metric("RMSE", f"{rmse:.2f}")
        col2.metric("MAE", f"{mae:.2f}")

        st.markdown("""
        **RMSE:** Measures how far predictions are from actual prices.  
        **MAE:** Average absolute difference between predicted and real prices.  
        Lower values indicate better accuracy.
        """)

        fig = go.Figure()
        fig.add_trace(go.Scatter(y=real_prices, mode='lines', name='Actual'))
        fig.add_trace(go.Scatter(y=predictions_values, mode='lines', name='Predicted'))

        st.plotly_chart(fig, use_container_width=True)

        forecast_df = prediction.future_forecast(
            model, scaled_data, scaler, time_step
        )

        st.subheader("🔮 Next 7 Days Forecast")

        st.dataframe(
            forecast_df.style.set_properties(**{
                'text-align': 'center'
            }).set_table_styles([
                {'selector': 'th', 'props': [('text-align', 'center')]}
            ]),
            hide_index=True,
            use_container_width=True
        )
