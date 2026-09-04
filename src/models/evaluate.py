from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import pandas as pd

def compute_metrics(y_true, y_pred):
    return {
        'RMSE': root_mean_squared_error(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred),
    }


def plot_predicted_vs_actual(y_true, y_pred):
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(y_true, y_pred, alpha=0.4, s=15)
    lims = [y_true.min(), y_true.max()]
    axes[0].plot(lims, lims, 'r--', label='Perfect prediction')
    axes[0].set_xlabel('Actual price')
    axes[0].set_ylabel('Predicted price')
    axes[0].set_title('Predicted vs Actual')
    axes[0].legend()

    axes[1].scatter(y_true, residuals, alpha=0.4, s=15)
    axes[1].axhline(0, color='r', linestyle='--')
    axes[1].set_xlabel('Actual price')
    axes[1].set_ylabel('Residual (actual - predicted)')
    axes[1].set_title('Residuals vs Actual')

    plt.tight_layout()
    plt.show()

def compute_bracket_metrics(y_true, y_pred, threshold=30000):
    mask = y_true > threshold
    return {
        'high_end_MAE': mean_absolute_error(y_true[mask], y_pred[mask]),
        'low_end_MAE': mean_absolute_error(y_true[~mask], y_pred[~mask]),
    }