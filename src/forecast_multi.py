import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from src.config import WINDOW_SIZE


def prepare_input(df_recent, feature_cols, feature_scaler, window_size=WINDOW_SIZE):
    if len(df_recent) < window_size:
        raise ValueError(f"Expected at least {window_size} rows for forecasting, got {len(df_recent)}")

    df_scaled = df_recent.copy()
    df_scaled[feature_cols] = feature_scaler.transform(df_recent[feature_cols])
    X_input = df_scaled[feature_cols].values[-window_size:]
    return np.expand_dims(X_input, axis=0)


def recursive_forecast(
    model_path,
    feature_scaler_path,
    target_scaler_path,
    df_recent,
    feature_cols,
    steps=3,
    window_size=WINDOW_SIZE,
):
    model = load_model(model_path)
    feature_scaler = joblib.load(feature_scaler_path)
    target_scaler = joblib.load(target_scaler_path)

    df_temp = df_recent.copy()
    predictions = []

    for _ in range(steps):
        # Prepare input window
        X_input = prepare_input(df_temp, feature_cols, feature_scaler, window_size)

        # Predict next NDVI
        pred_scaled = model.predict(X_input)
        pred = target_scaler.inverse_transform(pred_scaled)[0][0]
        predictions.append(pred)

        # Build a new row to append
        new_row = df_temp.iloc[-1:].copy()
        new_row["NDVI"] = pred

        # Update lag features
        new_row["NDVI_lag1"] = df_temp["NDVI"].iloc[-1]
        new_row["NDVI_lag2"] = df_temp["NDVI"].iloc[-2]
        new_row["NDVI_lag3"] = df_temp["NDVI"].iloc[-3]

        # Climate variables remain unknown → keep last known values
        for var in ["tmean_16d", "ppt_16d", "soil_moisture"]:
            new_row[f"{var}_lag1"] = df_temp[var].iloc[-1]
            new_row[f"{var}_lag2"] = df_temp[var].iloc[-2]
            new_row[f"{var}_lag3"] = df_temp[var].iloc[-3]

        # Append new row to temporary dataframe
        df_temp = pd.concat([df_temp, new_row], ignore_index=True)

    return predictions
