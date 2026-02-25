import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def download_data(stock, start_date, end_date):
    return yf.download(stock, start=start_date, end=end_date)


def preprocess_data(data, time_step):

    features = data[['Close', 'Open', 'High', 'Low', 'Volume']]

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(features)

    train_size = int(len(scaled_data) * 0.8)

    train_data = scaled_data[:train_size]
    test_data = scaled_data[train_size - time_step:]

    return scaled_data, train_data, test_data, scaler


def create_sequences(data, time_step):
    X, y = [], []

    for i in range(time_step, len(data)):
        X.append(data[i - time_step:i])
        y.append(data[i][0])

    return np.array(X), np.array(y)
