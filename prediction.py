import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_model(model, X_test, y_test, scaler, scaled_data):

    predictions = model.predict(X_test, verbose=0)

    pred_full = np.zeros((predictions.shape[0], scaled_data.shape[1]))
    pred_full[:, 0] = predictions.flatten()

    real_full = np.zeros((y_test.shape[0], scaled_data.shape[1]))
    real_full[:, 0] = y_test.flatten()

    predictions = scaler.inverse_transform(pred_full)[:, 0]
    real_prices = scaler.inverse_transform(real_full)[:, 0]

    rmse = np.sqrt(mean_squared_error(real_prices, predictions))
    mae = mean_absolute_error(real_prices, predictions)

    return real_prices, predictions, rmse, mae


def future_forecast(model, scaled_data, scaler, time_step):

    last_sequence = scaled_data[-time_step:]
    future_input = last_sequence.reshape(1, time_step, scaled_data.shape[1])

    future_preds = []

    for _ in range(7):
        next_pred = model.predict(future_input, verbose=0)
        future_preds.append(next_pred[0][0])

        next_row = future_input[0, -1, :].copy()
        next_row[0] = next_pred[0][0]

        future_input = np.append(
            future_input[:, 1:, :],
            next_row.reshape(1, 1, scaled_data.shape[1]),
            axis=1
        )

    # Inverse scaling
    future_preds = scaler.inverse_transform(
        np.column_stack([future_preds] +
                        [np.zeros(7) for _ in range(scaled_data.shape[1] - 1)])
    )[:, 0]

    # FORCE 2 DECIMAL FORMAT
    future_preds = [f"{x:.2f}" for x in future_preds]

    future_dates = pd.date_range(
        start=datetime.today() + timedelta(days=1),
        periods=7
    )

    forecast_df = pd.DataFrame({
        "Day": range(1, 8),
        "Date": future_dates.date,
        "Predicted Close Price": future_preds
    })

    return forecast_df
