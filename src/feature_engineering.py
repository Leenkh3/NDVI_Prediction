import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def add_time_features(df):
    """Add DOY, Month, and seasonal encodings."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["DOY"] = df["Date"].dt.dayofyear
    df["Month"] = df["Date"].dt.month

    # Optional: seasonal encoding
    df["sin_DOY"] = np.sin(2 * np.pi * df["DOY"] / 365)
    df["cos_DOY"] = np.cos(2 * np.pi * df["DOY"] / 365)

    return df

def encode_region(df):
    """One-hot encode the Region column."""
    encoder = OneHotEncoder(sparse_output=False)
    region_encoded = encoder.fit_transform(df[["Region"]])

    region_df = pd.DataFrame(
        region_encoded,
        columns=encoder.get_feature_names_out(["Region"])
    )

    df_encoded = pd.concat([df.reset_index(drop=True), region_df], axis=1)
    return df_encoded, encoder
