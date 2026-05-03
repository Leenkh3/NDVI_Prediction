"""
NDVI Time-Series Forecasting with Multiple Sequence Models
"""

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.data_preprocessing import (
    add_lags,
    apply_feature_target_scalers,
    clean_data,
    encode_region,
    fit_feature_target_scalers,
    load_and_merge_raw_data,
    save_processed_data,
)
from src.config import WINDOW_SIZE
from src.evaluate import compute_metrics, mc_dropout_predictions
from src.evaluate_dashboard import evaluation_dashboard
from src.feature_engineering import add_time_features
from src.model_builder import build_model_by_name
from src.sequence_builder import create_sequences, split_time_series
from src.visualize import (
    plot_avg_loss_curves_by_model,
    plot_class_specific_loss_curves,
    plot_loss_curves,
    plot_min_validation_loss_comparison,
)

CLASSES = ["Forest", "Grassland", "Cropland"]
NEURAL_MODEL_NAMES = ["lstm", "gru", "bilstm", "cnn_lstm", "cnn"]
BASELINE_MODEL_NAMES = ["persistence", "ridge", "random_forest", "hist_gbrt"]
PROCESSED_DATA_PATH = "data/processed/merged_with_lags_encoded.csv"
MODEL_ROOT = Path("models/saved_models")
PLOT_ROOT = Path("results/plots")
METRICS_ROOT = Path("results/model_comparison")
BASELINE_ROOT = Path("models/baselines")

MODEL_CONFIGS = {
    "lstm": {
        "build_kwargs": {"units": 64, "dense_units": (32, 16), "dropout_rate": 0.15, "learning_rate": 5e-4},
        "fit_kwargs": {"epochs": 100, "batch_size": 32},
    },
    "gru": {
        "build_kwargs": {"units": 64, "dense_units": (32, 16), "dropout_rate": 0.15, "learning_rate": 5e-4},
        "fit_kwargs": {"epochs": 100, "batch_size": 32},
    },
    "bilstm": {
        "build_kwargs": {"units": 32, "dense_units": (32, 16), "dropout_rate": 0.2, "learning_rate": 3e-4},
        "fit_kwargs": {"epochs": 110, "batch_size": 32},
    },
    "cnn_lstm": {
        "build_kwargs": {
            "conv_filters": (64, 32),
            "lstm_units": 48,
            "dense_units": (32,),
            "dropout_rate": 0.15,
            "learning_rate": 4e-4,
        },
        "fit_kwargs": {"epochs": 110, "batch_size": 32},
    },
    "cnn": {
        "build_kwargs": {"conv_filters": (32, 16), "dense_units": (32, 16), "dropout_rate": 0.2, "learning_rate": 3e-4},
        "fit_kwargs": {"epochs": 90, "batch_size": 16},
    },
}


def build_feature_columns(df):
    return [
        "NDVI",
        "tmean_16d",
        "ppt_16d",
        "soil_moisture",
        "clay",
        "sand",
        "silt",
        "soc",
        "elevation",
        "NDVI_lag1",
        "NDVI_lag2",
        "NDVI_lag3",
        "tmean_16d_lag1",
        "tmean_16d_lag2",
        "tmean_16d_lag3",
        "ppt_16d_lag1",
        "ppt_16d_lag2",
        "ppt_16d_lag3",
        "soil_moisture_lag1",
        "soil_moisture_lag2",
        "soil_moisture_lag3",
        "sin_DOY",
        "cos_DOY",
    ] + [col for col in df.columns if col.startswith("Region_")]


def preprocess_dataset():
    df = load_and_merge_raw_data("data/raw")
    df = clean_data(df)
    df = add_lags(df, lags=[1, 2, 3])
    df = add_time_features(df)
    df, _ = encode_region(df)
    save_processed_data(df, PROCESSED_DATA_PATH)
    return df


def prepare_class_data(df, class_name):
    df_class = df[df["Class"] == class_name].copy()
    df_class = df_class.sort_values(["Date", "Region"]).reset_index(drop=True)
    feature_cols = build_feature_columns(df)
    train_end = int(len(df_class) * 0.7)
    if train_end == 0:
        raise ValueError(f"No training rows available for class {class_name}")

    df_train_rows = df_class.iloc[:train_end].copy()
    feature_scaler, target_scaler = fit_feature_target_scalers(df_train_rows, feature_cols)
    df_scaled = apply_feature_target_scalers(
        df_class,
        feature_cols,
        feature_scaler,
        target_scaler,
    )

    X, y = create_sequences(df_scaled, feature_cols, window_size=WINDOW_SIZE)
    target_dates = df_class["Date"].iloc[WINDOW_SIZE:].reset_index(drop=True).to_numpy()

    X_train, y_train, X_val, y_val, X_test, y_test = split_time_series(X, y)
    _, _, _, _, _, dates_test = split_time_series(target_dates, target_dates)

    return {
        "df_class": df_class,
        "feature_cols": feature_cols,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "dates_test": dates_test,
    }


def make_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
    ]


def flatten_sequences(X):
    return X.reshape(X.shape[0], -1)


def build_baseline_predictions(prepared):
    X_train_flat = flatten_sequences(prepared["X_train"])
    X_val_flat = flatten_sequences(prepared["X_val"])
    X_test_flat = flatten_sequences(prepared["X_test"])
    y_train = prepared["y_train"]
    y_val = prepared["y_val"]
    y_test = prepared["y_test"]

    val_train_flat = np.concatenate([X_train_flat, X_val_flat], axis=0)
    val_train_y = np.concatenate([y_train, y_val], axis=0)

    baseline_predictions = {
        "persistence": prepared["X_test"][:, -1, 0],
    }

    ridge = Ridge(alpha=1.0)
    ridge.fit(val_train_flat, val_train_y)
    baseline_predictions["ridge"] = ridge.predict(X_test_flat)
    joblib.dump(ridge, BASELINE_ROOT / f"ridge_{prepared['class_name']}.joblib")

    random_forest = RandomForestRegressor(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=1,
    )
    random_forest.fit(val_train_flat, val_train_y)
    baseline_predictions["random_forest"] = random_forest.predict(X_test_flat)
    joblib.dump(random_forest, BASELINE_ROOT / f"random_forest_{prepared['class_name']}.joblib")

    hist_gbrt = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=8,
        max_iter=400,
        min_samples_leaf=10,
        random_state=42,
    )
    hist_gbrt.fit(val_train_flat, val_train_y)
    baseline_predictions["hist_gbrt"] = hist_gbrt.predict(X_test_flat)
    joblib.dump(hist_gbrt, BASELINE_ROOT / f"hist_gbrt_{prepared['class_name']}.joblib")

    return {
        "predictions": baseline_predictions,
        "y_test": y_test,
    }


def save_experiment_artifacts(model_name, class_name, model, history, feature_scaler, target_scaler):
    model_dir = MODEL_ROOT / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    model.save(model_dir / f"{model_name}_{class_name}.keras")
    joblib.dump(feature_scaler, model_dir / f"feature_scaler_{class_name}.joblib")
    joblib.dump(target_scaler, model_dir / f"target_scaler_{class_name}.joblib")

    with open(model_dir / f"history_{class_name}.json", "w") as f:
        json.dump(history.history, f)


def evaluate_model(model_name, class_name, model, prepared):
    model_plot_dir = PLOT_ROOT / model_name / class_name.lower()
    model_plot_dir.mkdir(parents=True, exist_ok=True)

    evaluation_dashboard(
        class_name=f"{class_name} - {model_name.upper()}",
        model=model,
        target_scaler=prepared["target_scaler"],
        X_test=prepared["X_test"],
        y_test=prepared["y_test"],
        dates_test=prepared["dates_test"],
        df_class=prepared["df_class"],
        history_path=MODEL_ROOT / model_name / f"history_{class_name}.json",
        output_dir=model_plot_dir,
    )

    y_pred_scaled = model.predict(prepared["X_test"], verbose=0)
    y_pred = prepared["target_scaler"].inverse_transform(y_pred_scaled)
    y_true = prepared["target_scaler"].inverse_transform(prepared["y_test"].reshape(-1, 1))
    mean_pred, std_pred = mc_dropout_predictions(
        model,
        prepared["X_test"],
        prepared["target_scaler"],
        n_samples=50,
    )

    rmse, mae, r2 = compute_metrics(y_true, y_pred)
    return {
        "Class": class_name,
        "Model": model_name,
        "Family": "neural",
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MC_Mean_Last": float(mean_pred[-1]),
        "MC_Std_Last": float(std_pred[-1]),
    }


def evaluate_baseline(model_name, class_name, y_pred_scaled, prepared):
    y_pred_scaled = np.asarray(y_pred_scaled).reshape(-1, 1)
    y_true = prepared["target_scaler"].inverse_transform(prepared["y_test"].reshape(-1, 1))
    y_pred = prepared["target_scaler"].inverse_transform(y_pred_scaled)
    rmse, mae, r2 = compute_metrics(y_true, y_pred)
    return {
        "Class": class_name,
        "Model": model_name,
        "Family": "baseline",
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "MC_Mean_Last": np.nan,
        "MC_Std_Last": np.nan,
    }


def save_metrics_tables(records):
    METRICS_ROOT.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(records)
    metrics_df.to_csv(METRICS_ROOT / "metrics_by_class_model.csv", index=False)

    pivot_rmse = metrics_df.pivot(index="Class", columns="Model", values="RMSE").reset_index()
    pivot_mae = metrics_df.pivot(index="Class", columns="Model", values="MAE").reset_index()
    pivot_r2 = metrics_df.pivot(index="Class", columns="Model", values="R2").reset_index()

    pivot_rmse.to_csv(METRICS_ROOT / "rmse_comparison.csv", index=False)
    pivot_mae.to_csv(METRICS_ROOT / "mae_comparison.csv", index=False)
    pivot_r2.to_csv(METRICS_ROOT / "r2_comparison.csv", index=False)


def save_loss_curve_summaries():
    for model_name in NEURAL_MODEL_NAMES:
        history_dir = MODEL_ROOT / model_name
        if history_dir.exists():
            plot_loss_curves(
                history_dir,
                CLASSES,
                output_dir=PLOT_ROOT / model_name,
            )

    plot_avg_loss_curves_by_model(MODEL_ROOT, NEURAL_MODEL_NAMES, CLASSES, output_dir=PLOT_ROOT)
    plot_class_specific_loss_curves(MODEL_ROOT, NEURAL_MODEL_NAMES, CLASSES, output_dir=PLOT_ROOT)
    plot_min_validation_loss_comparison(MODEL_ROOT, NEURAL_MODEL_NAMES, CLASSES, output_dir=PLOT_ROOT)


def main():
    preprocess_dataset()

    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])

    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)
    BASELINE_ROOT.mkdir(parents=True, exist_ok=True)

    metrics_records = []

    for class_name in CLASSES:
        print(f"\n=== Preparing data for {class_name} ===")
        prepared = prepare_class_data(df, class_name)
        prepared["class_name"] = class_name
        input_shape = (prepared["X_train"].shape[1], prepared["X_train"].shape[2])

        baseline_results = build_baseline_predictions(prepared)
        for model_name, y_pred_scaled in baseline_results["predictions"].items():
            metrics = evaluate_baseline(model_name, class_name, y_pred_scaled, prepared)
            metrics_records.append(metrics)
            print(
                f"{class_name} / {model_name.upper()} - "
                f"RMSE: {metrics['RMSE']:.4f}, "
                f"MAE: {metrics['MAE']:.4f}, "
                f"R²: {metrics['R2']:.4f}"
            )

        for model_name in NEURAL_MODEL_NAMES:
            print(f"\n=== Training {model_name.upper()} for {class_name} ===")
            config = MODEL_CONFIGS[model_name]
            model = build_model_by_name(model_name, input_shape, **config["build_kwargs"])
            history = model.fit(
                prepared["X_train"],
                prepared["y_train"],
                validation_data=(prepared["X_val"], prepared["y_val"]),
                epochs=config["fit_kwargs"]["epochs"],
                batch_size=config["fit_kwargs"]["batch_size"],
                callbacks=make_callbacks(),
                verbose=1,
            )

            save_experiment_artifacts(
                model_name,
                class_name,
                model,
                history,
                prepared["feature_scaler"],
                prepared["target_scaler"],
            )

            metrics = evaluate_model(model_name, class_name, model, prepared)
            metrics_records.append(metrics)
            print(
                f"{class_name} / {model_name.upper()} - "
                f"RMSE: {metrics['RMSE']:.4f}, "
                f"MAE: {metrics['MAE']:.4f}, "
                f"R²: {metrics['R2']:.4f}"
            )

    save_metrics_tables(metrics_records)
    save_loss_curve_summaries()
    print(f"\nSaved comparison metrics to {METRICS_ROOT}")
    print(f"Saved model plots to {PLOT_ROOT}")


if __name__ == "__main__":
    main()
