from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_preprocessing import load_and_merge_raw_data
from src.visualize import plot_correlation_matrix


PROCESSED_DATA_PATH = Path("data/processed/merged_with_lags_encoded.csv")
RAW_DATA_DIR = Path("data/raw")
TABLE_DIR = Path("results/eda_tables")
PLOT_DIR = Path("results/eda_plots")

CORE_CONTINUOUS_VARS = ["NDVI", "tmean_16d", "ppt_16d", "soil_moisture"]
CLIMATE_VARS = ["tmean_16d", "ppt_16d", "soil_moisture"]
STATIC_ENV_VARS = ["clay", "sand", "silt", "soc", "elevation"]
LAG_VARS = [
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
]
TIME_VARS = ["DOY", "Month", "sin_DOY", "cos_DOY"]


def ensure_output_dirs():
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def save_table(df, filename):
    df.to_csv(TABLE_DIR / filename, index=False)


def save_figure(fig, filename):
    fig.savefig(PLOT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_date_axis(ax):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def load_datasets():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {PROCESSED_DATA_PATH}. Run main.py preprocessing first."
        )

    raw_df = load_and_merge_raw_data(str(RAW_DATA_DIR))
    processed_df = pd.read_csv(PROCESSED_DATA_PATH)
    processed_df["Date"] = pd.to_datetime(processed_df["Date"])
    return raw_df, processed_df


def build_variable_dictionary(df):
    descriptions = {
        "NDVI": ("Normalized Difference Vegetation Index", "unitless", "Target"),
        "tmean_16d": ("Mean air temperature over 16 days", "dataset unit", "Predictor"),
        "ppt_16d": ("Accumulated precipitation over 16 days", "dataset unit", "Predictor"),
        "soil_moisture": ("Soil moisture", "dataset unit", "Predictor"),
        "clay": ("Soil clay content", "dataset unit", "Predictor"),
        "sand": ("Soil sand content", "dataset unit", "Predictor"),
        "silt": ("Soil silt content", "dataset unit", "Predictor"),
        "soc": ("Soil organic carbon", "dataset unit", "Predictor"),
        "elevation": ("Elevation", "dataset unit", "Predictor"),
        "Date": ("Observation timestamp", "date", "Index"),
        "Class": ("Land-cover class", "category", "Grouping"),
        "Region": ("Region identifier", "category", "Grouping"),
        "DOY": ("Day of year", "day", "Engineered"),
        "Month": ("Calendar month", "month", "Engineered"),
        "sin_DOY": ("Cyclical seasonal encoding of day of year", "unitless", "Engineered"),
        "cos_DOY": ("Cyclical seasonal encoding of day of year", "unitless", "Engineered"),
    }

    rows = []
    for column in df.columns:
        if column.startswith("Region_"):
            rows.append((column, "One-hot encoded region flag", "0/1", "Engineered"))
        elif column in descriptions:
            rows.append((column, *descriptions[column]))
        elif "_lag" in column:
            rows.append((column, f"Lagged feature derived from {column.split('_lag')[0]}", "dataset unit", "Engineered"))
        else:
            rows.append((column, "Available dataset variable", "dataset-specific", "Raw/Derived"))

    variable_df = pd.DataFrame(rows, columns=["Variable", "Description", "Unit", "Role"])
    save_table(variable_df, "variable_dictionary.csv")


def build_count_tables(df):
    counts_by_class = df.groupby("Class").size().reset_index(name="Count")
    counts_by_region = df.groupby("Region").size().reset_index(name="Count")
    counts_by_class_region = df.groupby(["Class", "Region"]).size().reset_index(name="Count")

    save_table(counts_by_class, "counts_by_class.csv")
    save_table(counts_by_region, "counts_by_region.csv")
    save_table(counts_by_class_region, "counts_by_class_region.csv")


def build_summary_tables(raw_df, processed_df):
    missing = raw_df.isna().sum().reset_index()
    missing.columns = ["Variable", "MissingCount"]
    missing["MissingPct"] = missing["MissingCount"] / len(raw_df) * 100
    save_table(missing.sort_values("MissingPct", ascending=False), "missing_values_raw.csv")

    overall_stats = processed_df[CORE_CONTINUOUS_VARS].describe().transpose().reset_index()
    overall_stats.rename(columns={"index": "Variable"}, inplace=True)
    save_table(overall_stats, "summary_stats_overall.csv")

    by_class = (
        processed_df.groupby("Class")[CORE_CONTINUOUS_VARS]
        .describe()
        .stack(level=0)
        .reset_index()
    )
    by_class.rename(columns={"level_1": "Variable"}, inplace=True)
    save_table(by_class, "summary_stats_by_class.csv")

    by_region = (
        processed_df.groupby("Region")[CORE_CONTINUOUS_VARS]
        .describe()
        .stack(level=0)
        .reset_index()
    )
    by_region.rename(columns={"level_1": "Variable"}, inplace=True)
    save_table(by_region, "summary_stats_by_region.csv")


def plot_missing_values(raw_df):
    missing = raw_df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 6))
    missing.plot(kind="bar", ax=ax, color="steelblue")
    ax.set_title("Missing Values by Variable")
    ax.set_ylabel("Missing Count")
    ax.set_xlabel("Variable")
    fig.tight_layout()
    save_figure(fig, "missing_values_bar.png")


def plot_histograms(processed_df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, col in zip(axes.flatten(), CORE_CONTINUOUS_VARS):
        sns.histplot(processed_df[col], kde=True, ax=ax, color="teal")
        ax.set_title(f"Distribution of {col}")
    fig.tight_layout()
    save_figure(fig, "core_variable_histograms.png")


def plot_boxplots(processed_df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, col in zip(axes.flatten(), CORE_CONTINUOUS_VARS):
        sns.boxplot(y=processed_df[col], ax=ax, color="goldenrod")
        ax.set_title(f"Boxplot of {col}")
        ax.set_ylabel(col)
    fig.tight_layout()
    save_figure(fig, "core_variable_boxplots.png")


def plot_ndvi_timeseries_overall(processed_df):
    overall = processed_df.groupby("Date", as_index=False)["NDVI"].mean()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(overall["Date"], overall["NDVI"], color="forestgreen")
    ax.set_title("Overall NDVI Time Series")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean NDVI")
    format_date_axis(ax)
    fig.tight_layout()
    save_figure(fig, "ndvi_timeseries_overall.png")


def plot_ndvi_timeseries_by_class(processed_df):
    class_ts = processed_df.groupby(["Date", "Class"], as_index=False)["NDVI"].mean()
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.lineplot(data=class_ts, x="Date", y="NDVI", hue="Class", ax=ax)
    ax.set_title("NDVI Time Series by Class")
    ax.set_xlabel("Date")
    ax.set_ylabel("Mean NDVI")
    format_date_axis(ax)
    fig.tight_layout()
    save_figure(fig, "ndvi_timeseries_by_class.png")


def plot_ndvi_seasonality_by_class(processed_df):
    seasonality = processed_df.groupby(["Month", "Class"], as_index=False)["NDVI"].mean()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=seasonality, x="Month", y="NDVI", hue="Class", marker="o", ax=ax)
    ax.set_title("Seasonal NDVI Pattern by Class")
    ax.set_xlabel("Month")
    ax.set_ylabel("Mean NDVI")
    fig.tight_layout()
    save_figure(fig, "ndvi_seasonality_by_class.png")


def plot_ndvi_boxplot_by_class(processed_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=processed_df, x="Class", y="NDVI", ax=ax)
    ax.set_title("NDVI Distribution by Class")
    fig.tight_layout()
    save_figure(fig, "ndvi_boxplot_by_class.png")


def plot_climate_boxplots_by_class(processed_df):
    melted = processed_df.melt(
        id_vars=["Class"],
        value_vars=CLIMATE_VARS,
        var_name="Variable",
        value_name="Value",
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.boxplot(data=melted, x="Variable", y="Value", hue="Class", ax=ax)
    ax.set_title("Climate Variables by Class")
    fig.tight_layout()
    save_figure(fig, "climate_boxplots_by_class.png")


def plot_ndvi_by_region(processed_df):
    region_mean = processed_df.groupby("Region", as_index=False)["NDVI"].mean()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=region_mean, x="Region", y="NDVI", ax=ax, color="slateblue")
    ax.set_title("Mean NDVI by Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Mean NDVI")
    fig.tight_layout()
    save_figure(fig, "ndvi_by_region.png")


def plot_ndvi_by_class_region(processed_df):
    fig, ax = plt.subplots(figsize=(14, 7))
    sns.boxplot(data=processed_df, x="Region", y="NDVI", hue="Class", ax=ax)
    ax.set_title("NDVI by Class and Region")
    fig.tight_layout()
    save_figure(fig, "ndvi_by_class_region.png")


def plot_lag_scatterplots(processed_df):
    for lag in (1, 2, 3):
        fig, ax = plt.subplots(figsize=(7, 7))
        sns.scatterplot(
            data=processed_df.sample(min(len(processed_df), 3000), random_state=42),
            x=f"NDVI_lag{lag}",
            y="NDVI",
            hue="Class",
            alpha=0.5,
            ax=ax,
        )
        ax.set_title(f"NDVI vs NDVI_lag{lag}")
        fig.tight_layout()
        save_figure(fig, f"ndvi_lag_scatter_lag{lag}.png")


def plot_autocorrelation(processed_df, max_lag=24):
    autocorr_rows = []
    for class_name, df_class in processed_df.groupby("Class"):
        series = df_class.sort_values("Date")["NDVI"].reset_index(drop=True)
        for lag in range(1, max_lag + 1):
            autocorr_rows.append(
                {
                    "Class": class_name,
                    "Lag": lag,
                    "Autocorrelation": series.autocorr(lag=lag),
                }
            )

    acf_df = pd.DataFrame(autocorr_rows)
    save_table(acf_df, "ndvi_autocorrelation_by_class.csv")

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.lineplot(data=acf_df, x="Lag", y="Autocorrelation", hue="Class", marker="o", ax=ax)
    ax.set_title("NDVI Autocorrelation by Class")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    fig.tight_layout()
    save_figure(fig, "ndvi_autocorrelation_by_class.png")


def build_baseline_metrics(processed_df):
    region_cols = [col for col in processed_df.columns if col.startswith("Region_")]
    feature_cols = STATIC_ENV_VARS + LAG_VARS + TIME_VARS + region_cols
    feature_cols = [col for col in feature_cols if col in processed_df.columns]

    rows = []
    for class_name, df_class in processed_df.groupby("Class"):
        df_class = df_class.sort_values("Date").reset_index(drop=True)
        train_end = int(len(df_class) * 0.7)
        val_end = int(len(df_class) * 0.85)
        train_df = df_class.iloc[:train_end]
        test_df = df_class.iloc[val_end:]

        y_test = test_df["NDVI"].to_numpy()

        persistence_pred = test_df["NDVI_lag1"].to_numpy()
        rows.append(
            baseline_row("Persistence", class_name, y_test, persistence_pred)
        )

        lr = LinearRegression()
        lr.fit(train_df[feature_cols], train_df["NDVI"])
        lr_pred = lr.predict(test_df[feature_cols])
        rows.append(
            baseline_row("LinearRegression", class_name, y_test, lr_pred)
        )

    baseline_df = pd.DataFrame(rows)
    save_table(baseline_df, "baseline_metrics.csv")


def baseline_row(model_name, class_name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "Model": model_name,
        "Class": class_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


def generate_correlation_matrices(processed_df):
    plot_correlation_matrix(processed_df, "overall", output_dir=PLOT_DIR)
    for class_name, df_class in processed_df.groupby("Class"):
        plot_correlation_matrix(df_class, class_name, output_dir=PLOT_DIR)
    # Select only NDVI, climate variables, and their lags
    corr_vars = [
        'NDVI', 'tmean_16d', 'ppt_16d', 'soil_moisture',
        'NDVI_lag1','tmean_16d_lag1', 'ppt_16d_lag1', 'soil_moisture_lag1',
        'NDVI_lag2', 'tmean_16d_lag2', 'ppt_16d_lag2', 'soil_moisture_lag2',
        'NDVI_lag3','tmean_16d_lag3', 'ppt_16d_lag3', 'soil_moisture_lag3'
    ]

    df_corr = processed_df[corr_vars]
    plot_correlation_matrix(df_corr, "ndvi_climate_lags", output_dir=PLOT_DIR)

    
    



def main():
    ensure_output_dirs()
    raw_df, processed_df = load_datasets()

    build_variable_dictionary(processed_df)
    build_count_tables(processed_df)
    build_summary_tables(raw_df, processed_df)
    build_baseline_metrics(processed_df)

    plot_missing_values(raw_df)
    plot_histograms(processed_df)
    plot_boxplots(processed_df)
    plot_ndvi_timeseries_overall(processed_df)
    plot_ndvi_timeseries_by_class(processed_df)
    plot_ndvi_seasonality_by_class(processed_df)
    plot_ndvi_boxplot_by_class(processed_df)
    plot_climate_boxplots_by_class(processed_df)
    plot_ndvi_by_region(processed_df)
    plot_ndvi_by_class_region(processed_df)
    plot_lag_scatterplots(processed_df)
    plot_autocorrelation(processed_df)
    generate_correlation_matrices(processed_df)

    print(f"EDA tables saved to {TABLE_DIR}")
    print(f"EDA plots saved to {PLOT_DIR}")


if __name__ == "__main__":
    main()
