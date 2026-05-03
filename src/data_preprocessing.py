import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RAW_TO_STANDARD_COLUMNS = {
    "date": "Date",
    "class": "Class",
    "KISTAJ_KOD": "Region",
}


# ============================================================
#  Load and merge multiple raw CSV files
# ============================================================
def load_and_merge_raw_data(folder_path):
    dfs = []
    for file in os.listdir(folder_path):
        if file.endswith(".csv"):
            df = pd.read_csv(os.path.join(folder_path, file))
            df = df.rename(columns=RAW_TO_STANDARD_COLUMNS)
            missing_cols = {"Date", "Class", "Region"} - set(df.columns)
            if missing_cols:
                raise ValueError(
                    f"{file} is missing required columns after normalization: {sorted(missing_cols)}"
                )
            df["Date"] = pd.to_datetime(df["Date"])
            dfs.append(df)

    if not dfs:
        raise ValueError(f"No CSV files found in {folder_path}")

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df.sort_values("Date").reset_index(drop=True)
    return full_df


# ============================================================
#  Clean data
# ============================================================
def clean_data(df):
    df = df.copy()
    df = df.dropna()
    df = df[df["NDVI"].between(-1, 1)]
    df = df.sort_values(["Class", "Region", "Date"]).reset_index(drop=True)
    return df


# ============================================================
#  Add lagged features
# ============================================================
def add_lags(df, lags=[1, 2, 3]):
    df = df.sort_values(["Class", "Region", "Date"]).reset_index(drop=True)
    grouped = df.groupby(["Class", "Region"], group_keys=False)

    for lag in lags:
        df[f"NDVI_lag{lag}"] = grouped["NDVI"].shift(lag)
        df[f"tmean_16d_lag{lag}"] = grouped["tmean_16d"].shift(lag)
        df[f"ppt_16d_lag{lag}"] = grouped["ppt_16d"].shift(lag)
        df[f"soil_moisture_lag{lag}"] = grouped["soil_moisture"].shift(lag)

    return df.dropna().reset_index(drop=True)


# ============================================================
#  Encode Region
# ============================================================
def encode_region(df):
    encoder = OneHotEncoder(sparse_output=False)
    region_encoded = encoder.fit_transform(df[["Region"]])

    region_df = pd.DataFrame(
        region_encoded,
        columns=encoder.get_feature_names_out(["Region"])
    )

    df_encoded = pd.concat([df.reset_index(drop=True), region_df], axis=1)
    return df_encoded, encoder


# ============================================================
#  Standardize numeric columns (z-score)
# ============================================================
def scale_features_and_target(df, feature_cols, target_col="NDVI"):
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = feature_scaler.fit_transform(df[feature_cols])
    df_scaled[f"{target_col}_target"] = target_scaler.fit_transform(df[[target_col]])
    return df_scaled, feature_scaler, target_scaler


def fit_feature_target_scalers(df_train, feature_cols, target_col="NDVI"):
    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()
    feature_scaler.fit(df_train[feature_cols])
    target_scaler.fit(df_train[[target_col]])
    return feature_scaler, target_scaler


def apply_feature_target_scalers(
    df,
    feature_cols,
    feature_scaler,
    target_scaler,
    target_col="NDVI",
):
    df_scaled = df.copy()
    df_scaled[feature_cols] = feature_scaler.transform(df[feature_cols])
    df_scaled[f"{target_col}_target"] = target_scaler.transform(df[[target_col]])
    return df_scaled


# ============================================================
#  Save processed dataset
# ============================================================
def save_processed_data(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved processed dataset to {path}")
