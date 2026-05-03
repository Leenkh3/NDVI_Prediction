import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

from src.config import WINDOW_SIZE


def prepare_input(df, feature_cols, feature_scaler, window_size=WINDOW_SIZE):
    if len(df) < window_size:
        raise ValueError(f"Expected at least {window_size} rows for forecasting, got {len(df)}")

    df_scaled = df.copy()
    df_scaled[feature_cols] = feature_scaler.transform(df[feature_cols])

    X_input = df_scaled[feature_cols].values[-window_size:]
    return np.expand_dims(X_input, axis=0)


def forecast_next_ndvi(model_path, feature_scaler_path, target_scaler_path, df_recent, feature_cols):
    model = load_model(model_path)
    feature_scaler = joblib.load(feature_scaler_path)
    target_scaler = joblib.load(target_scaler_path)

    X_input = prepare_input(df_recent, feature_cols, feature_scaler)

    pred_scaled = model.predict(X_input)
    pred = target_scaler.inverse_transform(pred_scaled)

    return float(pred[0][0])
