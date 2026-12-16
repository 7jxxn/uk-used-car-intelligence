import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict:
  """Return MAE, MSE, RMSE, R² (GBP £ scale after inverse log transform)."""
  mse = mean_squared_error(y_true, y_pred)
  return {
      "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
      "MSE": round(float(mse), 2),
      "RMSE": round(float(np.sqrt(mse)), 2),
      "R2": round(float(r2_score(y_true, y_pred)), 4),
  }


def plot_residuals(y_true, y_pred, ax_list=None, title_prefix=""):
  residuals = y_true - y_pred
  if ax_list is None:
    fig, ax_list = plt.subplots(1, 2, figsize=(14, 5))

  ax_list[0].scatter(y_pred, residuals, alpha=0.3, s=10)
  ax_list[0].axhline(0, color="red", linestyle="--")
  ax_list[0].set_xlabel("Predicted Price (£)")
  ax_list[0].set_ylabel("Residual (Actual - Predicted)")
  ax_list[0].set_title(f"{title_prefix} Residuals vs Predicted")

  ax_list[1].hist(residuals, bins=40)
  ax_list[1].axvline(0, color="red", linestyle="--")
  ax_list[1].set_xlabel("Residual (£)")
  ax_list[1].set_title(f"{title_prefix} Residual Distribution")
  return ax_list


def plot_prediction_error(y_true, y_pred, ax=None, title=""):
  if ax is None:
    fig, ax = plt.subplots(figsize=(7, 7))
  ax.scatter(y_true, y_pred, alpha=0.3, s=10)
  lims = [0, max(np.max(y_true), np.max(y_pred))]
  ax.plot(lims, lims, "r--", label="Perfect prediction")
  ax.set_xlabel("Actual Selling Price (£)")
  ax.set_ylabel("Predicted Selling Price (£)")
  ax.set_title(title or "Prediction Error Plot")
  ax.legend()
  return ax