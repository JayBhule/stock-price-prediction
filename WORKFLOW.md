# 🔄 Full Project Workflow – Stock Price Prediction (LSTM)

This document explains the complete working flow of the Stock Price Prediction project step-by-step.

---

# 📌 1️⃣ User Interaction (Streamlit UI)

When the application starts:

- User selects one or more stocks.
- User selects Time Step (sequence length).
- User chooses:
  - Load Saved Model (Fast)
  - Train New Model (Slow)
- User clicks "Run Prediction".

---

# 📥 2️⃣ Data Download (1_data_processing.py)

Function Used:
download_data()

Steps:
- Fetch historical stock data using yfinance.
- Data starts from January 1, 2020.
- Remove missing values.
- Add technical feature:
  - 20-Day Moving Average (MA20)

Output:
Cleaned DataFrame with stock features.

---

# 🔄 3️⃣ Data Preprocessing

Function Used:
preprocess_data()

Steps:
- Select important features:
  - Close
  - Open
  - High
  - Low
  - Volume
  - MA20
- Apply MinMaxScaler (scales data between 0 and 1).
- Split dataset into:
  - 80% Training Data
  - 20% Testing Data

Output:
- Scaled Data
- Train Data
- Test Data
- Scaler Object

---

# 🧠 4️⃣ Sequence Creation

Function Used:
create_sequences()

Purpose:
LSTM needs 3D input shape:
(Samples, Time Steps, Features)

Steps:
- Create sliding window sequences.
- Example:
  If Time Step = 90,
  Model uses last 90 days to predict next day.

Output:
- X_train, y_train
- X_test, y_test

---

# 🏗 5️⃣ Model Building (2_model_building.py)

Function Used:
build_model()

Architecture:

- LSTM Layer (100 units, return_sequences=True)
- Dropout (0.3)
- LSTM Layer (100 units)
- Dropout (0.3)
- Dense Layer (1 output)

Loss Function:
Mean Squared Error

Optimizer:
Adam

---

# 💾 6️⃣ Model Loading or Training (3_model_training.py)

Function Used:
load_or_train()

Logic:

IF user selects "Load Saved Model" AND model exists:
    → Load model from models/ folder
    → Get last modified date

ELSE:
    → Build new model
    → Train model
    → Save model to models/
    → Record current date

EarlyStopping is used to:
- Prevent overfitting
- Stop training if validation loss doesn't improve

Output:
- Trained or Loaded Model
- Model Last Updated Date
- Retrain Flag

---

# 📊 7️⃣ Model Evaluation (4_prediction.py)

Function Used:
evaluate_model()

Steps:
- Predict on test data.
- Inverse scale predictions back to real prices.
- Calculate metrics:

RMSE (Root Mean Squared Error)
MAE (Mean Absolute Error)

These measure prediction accuracy.

Output:
- Real Prices
- Predicted Prices
- RMSE
- MAE

---

# 📈 8️⃣ Visualization

Using Plotly:

- Actual Price Line
- Predicted Price Line

Displayed interactively in Streamlit.

---

# 🔮 9️⃣ Future Forecast (Next 7 Days)

Function Used:
future_forecast()

Steps:
- Take last sequence of scaled data.
- Predict next day.
- Append predicted value to sequence.
- Repeat process 7 times.

Output:
DataFrame with:
- Future Dates
- Predicted Close Prices

---

# 🧾 10️⃣ Display Results in UI

App shows:

- Model Last Updated Date
- RMSE & MAE metrics
- Graph (Actual vs Predicted)
- Next 7 Days Forecast Table
- Disclaimer message

---

# 🔁 Complete Flow Summary

User Input  
↓  
Download Data  
↓  
Preprocess Data  
↓  
Create Sequences  
↓  
Load or Train Model  
↓  
Evaluate Model  
↓  
Show Metrics  
↓  
Predict Future 7 Days  
↓  
Display Results  

---

# ⚙️ Important Technical Concepts Used

- Time Series Forecasting
- LSTM (Long Short-Term Memory)
- MinMax Scaling
- Train/Test Split
- EarlyStopping
- Model Persistence (.h5)
- Modular Architecture
- Dynamic Module Import

---

# 🎯 Final Note

This model is:

- Educational
- Demonstration-based
- Not suitable for real-world trading

Future improvements could include:
- Technical indicators (RSI, MACD)
- Sentiment analysis
- Hyperparameter tuning
- Transformer-based models
- Hyperparameter optimization

---

End of Workflow Document.
