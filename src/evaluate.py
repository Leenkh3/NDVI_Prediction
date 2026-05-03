import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def compute_metrics(y_true, y_pred):
    """Return RMSE, MAE, R²."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def mc_dropout_predictions(model, X, target_scaler, n_samples=50):
    """
    Monte Carlo dropout: run model multiple times with dropout active.
    Returns mean prediction and std (uncertainty).
    """
    preds = []

    for _ in range(n_samples):
        # training=True keeps dropout active at inference
        y_pred = model(X, training=True).numpy()
        preds.append(y_pred)

    preds = np.stack(preds, axis=0)          # (n_samples, batch, 1)
    preds_mean = preds.mean(axis=0)          # (batch, 1)
    preds_std = preds.std(axis=0)            # (batch, 1)

    # Inverse scale
    preds_mean_inv = target_scaler.inverse_transform(preds_mean)
    preds_std_inv = preds_std / target_scaler.scale_[0]

    return preds_mean_inv.flatten(), preds_std_inv.flatten()
