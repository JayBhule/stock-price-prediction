# 📈 Stock Price Prediction using LSTM

An end-to-end Machine Learning project that predicts the next 7 days stock prices using LSTM (Long Short-Term Memory) neural networks and provides a simple interactive UI built with Streamlit.

---

## 🚀 Project Overview

This project demonstrates a complete machine learning pipeline:

- Data collection and preprocessing  
- Feature scaling  
- Sequence generation for time-series forecasting  
- LSTM model building and training  
- Future 7-day prediction  
- Interactive web application using Streamlit  

The goal of this project is to understand real-world time series forecasting and build a deployable ML system.

---

## 🧠 Machine Learning Approach

- **Model Type:** LSTM (Recurrent Neural Network)  
- **Problem Type:** Time Series Forecasting  
- **Input:** Historical stock closing prices  
- **Output:** Predicted next 7 days prices  
- **Framework:** TensorFlow / Keras  

### Why LSTM?

LSTM is specifically designed to handle sequential data and is very effective for time-series prediction because it can remember long-term dependencies.

---

## 🏗️ Project Structure


stock_prediction_CLI/
│
├── data_processing.py # Data cleaning and sequence generation
├── model_building.py # LSTM model architecture
├── model_training.py # Model training and saving
├── prediction.py # Future 7-day prediction logic
├── app.py # Streamlit web application
├── requirements.txt # Required dependencies
├── README.md
├── WORKFLOW.md
└── .gitignore


---

## 🔄 Workflow

1. Load historical stock data  
2. Normalize data using MinMaxScaler  
3. Create time-series sequences  
4. Train LSTM model  
5. Save trained model  
6. Predict next 7 days  
7. Display results in Streamlit UI  

---

## 🖥️ How To Run This Project

### Step 1: Clone Repository

```bash
git clone https://github.com/JayBhule/stock-price-prediction.git
cd stock-price-prediction
Step 2: Create Virtual Environment
python -m venv venv
venv\Scripts\activate
Step 3: Install Requirements
pip install -r requirements.txt
Step 4: Run Application
streamlit run app.py
📊 Technologies Used

Python

Pandas

NumPy

TensorFlow / Keras

Scikit-learn

Streamlit

Git & GitHub

📌 Key Features

✔ Modular code structure
✔ Clean separation of concerns
✔ Reusable model training pipeline
✔ Interactive UI
✔ Future prediction support
✔ Version controlled using Git

📈 Future Improvements

Add multiple stock support

Add model performance metrics (RMSE, MAE)

Deploy using Streamlit Cloud

Add database integration

Add model retraining feature

👨‍💻 Author

Jay Bhule
Final Year Computer Science Engineering Student
Passionate about Machine Learning and AI Systems

GitHub: https://github.com/JayBhule