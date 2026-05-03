import numpy as np
from src.config import WINDOW_SIZE


def create_sequences(df, feature_cols, window_size=WINDOW_SIZE, target_col="NDVI_target"):
    """Convert time-series into LSTM-ready sequences."""
    X, y = [], []
    data = df[feature_cols].values
    target = df[target_col].values

    for i in range(len(df) - window_size):
        X.append(data[i:i+window_size])
        y.append(target[i+window_size])

    return np.array(X), np.array(y)


def create_grouped_sequences(
    df,
    feature_cols,
    group_cols,
    window_size=WINDOW_SIZE,
    target_col="NDVI_target",
    date_col="Date",
):
    """Create sequences independently within each group to avoid mixing time series."""
    X_train, y_train, X_val, y_val, X_test, y_test = [], [], [], [], [], []
    dates_test = []

    for _, df_group in df.groupby(list(group_cols), sort=False):
        df_group = df_group.sort_values(date_col).reset_index(drop=True)
        if len(df_group) <= window_size:
            continue

        X_group, y_group = create_sequences(
            df_group,
            feature_cols,
            window_size=window_size,
            target_col=target_col,
        )
        target_dates = df_group[date_col].iloc[window_size:].to_numpy()

        n_sequences = len(X_group)
        train_end = int(n_sequences * 0.7)
        val_end = int(n_sequences * 0.85)

        if train_end == 0 or val_end <= train_end or val_end >= n_sequences:
            continue

        X_train.append(X_group[:train_end])
        y_train.append(y_group[:train_end])
        X_val.append(X_group[train_end:val_end])
        y_val.append(y_group[train_end:val_end])
        X_test.append(X_group[val_end:])
        y_test.append(y_group[val_end:])
        dates_test.append(target_dates[val_end:])

    return (
        np.concatenate(X_train, axis=0),
        np.concatenate(y_train, axis=0),
        np.concatenate(X_val, axis=0),
        np.concatenate(y_val, axis=0),
        np.concatenate(X_test, axis=0),
        np.concatenate(y_test, axis=0),
        np.concatenate(dates_test, axis=0),
    )

def split_time_series(X, y, train_ratio=0.7, val_ratio=0.15):
    """Chronological split: train → val → test."""
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:]
    )
