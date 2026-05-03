import json
import math
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def _slugify(name):
    return name.lower().replace(" ", "_")


def _format_date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    ax.grid(True, which="major", axis="x", alpha=0.35)
    ax.grid(True, which="minor", axis="x", alpha=0.15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def _save_and_close(fig, output_dir=None, filename=None):
    if output_dir and filename:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _load_history(history_path):
    with open(history_path, "r") as f:
        return json.load(f)


def _collect_model_histories(history_root, model_names, class_names):
    history_root = Path(history_root)
    histories = {}

    for model_name in model_names:
        model_histories = {}
        for class_name in class_names:
            history_path = history_root / model_name / f"history_{class_name}.json"
            if history_path.exists():
                model_histories[class_name] = _load_history(history_path)
        if model_histories:
            histories[model_name] = model_histories

    return histories


def _pad_history_series(series_list):
    max_len = max(len(series) for series in series_list)
    padded = np.full((len(series_list), max_len), np.nan, dtype=float)

    for idx, series in enumerate(series_list):
        padded[idx, :len(series)] = series

    return padded


def plot_loss_curve(history_path, class_name, output_dir=None):
    with open(history_path, "r") as f:
        history = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history["loss"], label="Train Loss")
    ax.plot(history["val_loss"], label="Validation Loss")
    ax.set_title(f"Loss Curve - {class_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    _save_and_close(fig, output_dir, f"loss_curve_{_slugify(class_name)}.png")


def plot_loss_curves(history_dir, class_names, output_dir=None):
    fig, ax = plt.subplots(figsize=(12, 7))

    for class_name in class_names:
        history = _load_history(Path(history_dir) / f"history_{class_name}.json")

        ax.plot(history["loss"], label=f"{class_name} - Train")
        ax.plot(history["val_loss"], label=f"{class_name} - Val")

    ax.set_title("Loss Curves for All Classes")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    _save_and_close(fig, output_dir, "loss_curves_all_classes.png")


def plot_avg_loss_curves_by_model(history_root, model_names, class_names, output_dir=None):
    histories = _collect_model_histories(history_root, model_names, class_names)
    if not histories:
        return

    n_models = len(histories)
    ncols = 2
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.5 * nrows), sharex=False, sharey=False)
    axes = np.atleast_1d(axes).flatten()

    for ax, model_name in zip(axes, histories):
        class_histories = histories[model_name]
        train_matrix = _pad_history_series([history["loss"] for history in class_histories.values()])
        val_matrix = _pad_history_series([history["val_loss"] for history in class_histories.values()])
        epochs = np.arange(1, train_matrix.shape[1] + 1)

        train_mean = np.nanmean(train_matrix, axis=0)
        val_mean = np.nanmean(val_matrix, axis=0)
        train_std = np.nanstd(train_matrix, axis=0)
        val_std = np.nanstd(val_matrix, axis=0)

        ax.plot(epochs, train_mean, color="tab:blue", linewidth=2, label="Train Mean")
        ax.plot(epochs, val_mean, color="tab:orange", linewidth=2, label="Validation Mean")
        ax.fill_between(epochs, train_mean - train_std, train_mean + train_std, color="tab:blue", alpha=0.15)
        ax.fill_between(epochs, val_mean - val_std, val_mean + val_std, color="tab:orange", alpha=0.15)
        ax.set_title(model_name.upper())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.grid(True, alpha=0.35)
        ax.legend()

    for ax in axes[n_models:]:
        ax.axis("off")

    fig.suptitle("Training vs Validation Loss Curves by Model (Averaged Across Classes)", y=1.02)
    fig.tight_layout()
    _save_and_close(fig, output_dir, "training_vs_validation_loss_curves_avg_classes.png")


def plot_class_specific_loss_curves(history_root, model_names, class_names, output_dir=None):
    histories = _collect_model_histories(history_root, model_names, class_names)
    if not histories:
        return

    palette = sns.color_palette("tab10", n_colors=len(model_names))
    model_colors = {model_name: palette[idx] for idx, model_name in enumerate(model_names)}

    fig, axes = plt.subplots(1, len(class_names), figsize=(18, 5), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, class_name in zip(axes, class_names):
        for model_name in model_names:
            history = histories.get(model_name, {}).get(class_name)
            if history is None:
                continue

            epochs = np.arange(1, len(history["val_loss"]) + 1)
            ax.plot(
                epochs,
                history["val_loss"],
                linewidth=2,
                color=model_colors[model_name],
                label=model_name.upper(),
            )

        ax.set_title(class_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Loss (MSE)")
        ax.grid(True, alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(model_names), 5), frameon=False)
    fig.suptitle("Class-Specific Validation Loss Curves Across Models", y=1.05)
    fig.tight_layout()
    _save_and_close(fig, output_dir, "class_specific_loss_curves.png")


def plot_min_validation_loss_comparison(history_root, model_names, class_names, output_dir=None):
    histories = _collect_model_histories(history_root, model_names, class_names)
    if not histories:
        return

    x = np.arange(len(model_names))
    width = 0.24
    offsets = np.linspace(-width, width, num=len(class_names))

    fig, ax = plt.subplots(figsize=(12, 6))

    for offset, class_name in zip(offsets, class_names):
        min_losses = []
        for model_name in model_names:
            history = histories.get(model_name, {}).get(class_name)
            min_losses.append(np.min(history["val_loss"]) if history is not None else np.nan)

        ax.bar(x + offset, min_losses, width=width, label=class_name)

    ax.set_title("Comparison of Minimum Validation Loss Across Models")
    ax.set_xlabel("Model")
    ax.set_ylabel("Minimum Validation Loss (MSE)")
    ax.set_xticks(x)
    ax.set_xticklabels([model_name.upper() for model_name in model_names], rotation=20, ha="right")
    ax.grid(True, axis="y", alpha=0.35)
    ax.legend(title="Class")
    fig.tight_layout()
    _save_and_close(fig, output_dir, "minimum_validation_loss_across_models.png")


def plot_predictions(y_true, y_pred, class_name, dates=None, output_dir=None, filename_prefix=""):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    fig, ax = plt.subplots(figsize=(12, 6))

    if dates is None:
        ax.plot(y_true, label="Actual NDVI")
        ax.plot(y_pred, label="Predicted NDVI")
        ax.set_xlabel("Time Step")
    else:
        ax.plot(dates, y_true, label="Actual NDVI")
        ax.plot(dates, y_pred, label="Predicted NDVI")
        _format_date_axis(ax)
        ax.set_xlabel("Date")

    ax.set_title(f"NDVI Forecasting - {class_name}")
    ax.set_ylabel("NDVI")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    filename = f"{filename_prefix}ndvi_forecasting_{_slugify(class_name)}.png"
    _save_and_close(fig, output_dir, filename)


def plot_scatter(y_true, y_pred, class_name, output_dir=None):
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, alpha=0.5)
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
    ax.set_title(f"Predicted vs Actual NDVI - {class_name}")
    ax.set_xlabel("Actual NDVI")
    ax.set_ylabel("Predicted NDVI")
    ax.grid(True)
    fig.tight_layout()
    _save_and_close(fig, output_dir, f"scatter_actual_vs_predicted_{_slugify(class_name)}.png")


def plot_residuals(y_true, y_pred, class_name, dates=None, output_dir=None):
    residuals = np.asarray(y_true).flatten() - np.asarray(y_pred).flatten()

    fig, ax = plt.subplots(figsize=(10, 5))

    if dates is None:
        ax.plot(residuals)
        ax.set_xlabel("Time Step")
    else:
        ax.plot(dates, residuals)
        _format_date_axis(ax)
        ax.set_xlabel("Date")

    ax.set_title(f"Residuals - {class_name}")
    ax.set_ylabel("Error")
    ax.grid(True)
    fig.tight_layout()
    _save_and_close(fig, output_dir, f"residuals_{_slugify(class_name)}.png")


def plot_correlation_matrix(df, class_name, output_dir=None, filename_prefix=""):
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        raise ValueError(f"No numeric columns available for correlation matrix: {class_name}")

    corr = numeric_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(22, 18))
    sns.heatmap(
        corr,
        mask=mask,
        cmap="viridis",
        ax=ax,
        square=True,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9},
    )
    ax.set_title(f"Correlation Matrix - {class_name}")
    ax.tick_params(axis="x", labelrotation=45, labelsize=12)
    ax.tick_params(axis="y", labelrotation=0, labelsize=12)
    fig.tight_layout()
    filename = f"{filename_prefix}correlation_matrix_{_slugify(class_name)}.png"
    _save_and_close(fig, output_dir, filename)
