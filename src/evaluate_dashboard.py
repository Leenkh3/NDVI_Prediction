import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.visualize import (
    plot_correlation_matrix,
    plot_loss_curve,
    plot_predictions,
    plot_residuals,
    plot_scatter,
)


def compute_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def evaluation_dashboard(
    class_name,
    model,
    target_scaler,
    X_test,
    y_test,
    dates_test,
    df_class,
    history_path,
    output_dir=None,
):
    print(f"\n=== Evaluation Dashboard for {class_name} ===")

    plot_loss_curve(history_path, class_name, output_dir=output_dir)

    y_pred = model.predict(X_test)
    y_pred = target_scaler.inverse_transform(y_pred)
    y_true = target_scaler.inverse_transform(y_test.reshape(-1, 1))

    plot_predictions(y_true, y_pred, class_name, dates=dates_test, output_dir=output_dir)
    plot_scatter(y_true, y_pred, class_name, output_dir=output_dir)
    plot_residuals(y_true, y_pred, class_name, dates=dates_test, output_dir=output_dir)
    plot_correlation_matrix(df_class, class_name, output_dir=output_dir)

    rmse, mae, r2 = compute_metrics(y_true, y_pred)
    print(f"\nMetrics for {class_name}:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  R²:   {r2:.4f}")
    print("\n=== Dashboard Complete ===\n")
