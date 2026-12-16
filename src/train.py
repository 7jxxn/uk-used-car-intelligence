import os
import time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from src.config import (
    HIGH_CARDINALITY_FEATURES,
    LOW_CARDINALITY_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    OUTLIER_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
)
from src.evaluate import regression_metrics
from src.features import (
    engineer_features,
    inverse_log_transform,
    log_transform_target,
)
from src.preprocessing import (
    apply_bounds,
    build_preprocessor,
    compute_iqr_bounds,
)
from xgboost import XGBRegressor


def load_raw_data() -> pd.DataFrame:
  if not RAW_DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found at {RAW_DATA_PATH}. Run merge_data.py first."
    )
  return pd.read_csv(RAW_DATA_PATH)


def get_search_spaces():
  return {
      "Linear Regression": (
          LinearRegression(),
          {"model__fit_intercept": [True, False]},
      ),
      "Decision Tree": (
          DecisionTreeRegressor(random_state=RANDOM_STATE),
          {
              "model__max_depth": [6, 10, 14, 18, None],
              "model__min_samples_split": [2, 10, 20],
              "model__min_samples_leaf": [1, 5, 10],
          },
      ),
      "AdaBoost": (
          AdaBoostRegressor(
              estimator=DecisionTreeRegressor(max_depth=6),
              random_state=RANDOM_STATE,
          ),
          {
              "model__n_estimators": [50, 100, 150],
              "model__learning_rate": [0.05, 0.1, 0.5, 1.0],
          },
      ),
      "Random Forest": (
          RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
          {
              "model__n_estimators": [100, 200],
              "model__max_depth": [10, 15, 20],
              "model__min_samples_leaf": [2, 5],
          },
      ),
      "XGBoost": (
          XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
          {
              "model__n_estimators": randint(200, 500),
              "model__max_depth": randint(4, 9),
              "model__learning_rate": uniform(0.03, 0.15),
              "model__subsample": uniform(0.7, 0.3),
              "model__colsample_bytree": uniform(0.7, 0.3),
          },
      ),
  }


def main(n_iter: int = 8, cv: int = 5):
  print("Loading data...")
  df = load_raw_data().drop_duplicates().reset_index(drop=True)
  print(f"Dataset shape after deduplication: {df.shape}")

  print("Engineering features...")
  df = engineer_features(df)

  feature_cols = (
      NUMERIC_FEATURES + HIGH_CARDINALITY_FEATURES + LOW_CARDINALITY_FEATURES
  )
  X = df[feature_cols].copy()
  y_raw = df[TARGET].copy()

  X_train, X_test, y_train_raw, y_test_raw = train_test_split(
      X, y_raw, test_size=0.2, random_state=RANDOM_STATE
  )

  print("Capping outliers (fit on train, applied to both splits)...")
  train_for_bounds = X_train.copy()
  train_for_bounds[TARGET] = y_train_raw.values
  bounds = compute_iqr_bounds(train_for_bounds, OUTLIER_COLUMNS)

  X_train = apply_bounds(
      X_train, {k: v for k, v in bounds.items() if k != TARGET}
  )
  X_test = apply_bounds(
      X_test, {k: v for k, v in bounds.items() if k != TARGET}
  )
  y_train_raw = (
      y_train_raw.clip(*bounds[TARGET]) if TARGET in bounds else y_train_raw
  )

  y_train = log_transform_target(y_train_raw)
  y_test = log_transform_target(y_test_raw)

  results = []
  fitted_pipelines = {}
  MODELS_DIR.mkdir(parents=True, exist_ok=True)

  for name, (model, param_dist) in get_search_spaces().items():
    print(f"\n--- Training & Tuning {name} ({cv}-fold CV) ---")
    pipe = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("model", model)]
    )

    actual_iter = 2 if name == "Linear Regression" else n_iter
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=actual_iter,
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)

    best_pipe = search.best_estimator_

    t1 = time.time()
    preds = inverse_log_transform(best_pipe.predict(X_test))
    infer_time = round(time.time() - t1, 4)

    # حفظ كل موديل لحساب حجمه وإتاحته في واجهة Streamlit
    safe_name = name.lower().replace(" ", "_")
    indiv_path = MODELS_DIR / f"reg_{safe_name}.pkl"
    joblib.dump(best_pipe, indiv_path)
    model_size_mb = round(os.path.getsize(indiv_path) / (1024 * 1024), 2)

    metrics = regression_metrics(inverse_log_transform(y_test), preds)
    print(
        f"{name} -> MAE: £{metrics['MAE']} | R2: {metrics['R2']} | Train:"
        f" {train_time}s | Size: {model_size_mb}MB"
    )

    results.append({
        "Model": name,
        "CV MAE (log)": round(-search.best_score_, 4),
        **metrics,
        "Train Time (s)": train_time,
        "Inference Time (s)": infer_time,
        "Model Size (MB)": model_size_mb,
        "Best Params": str(search.best_params_),
    })
    fitted_pipelines[name] = best_pipe

  results_df = pd.DataFrame(results).sort_values("MAE").reset_index(drop=True)
  results_df.to_csv(METRICS_PATH, index=False)
  print(
      "\nRegression Comparison Table:\n",
      results_df[["Model", "MAE", "RMSE", "R2", "Train Time (s)"]],
  )

  best_name = results_df.iloc[0]["Model"]
  joblib.dump(fitted_pipelines[best_name], MODEL_PATH)
  print(f"\nSaved best regression model ({best_name}) -> {MODEL_PATH}")


if __name__ == "__main__":
  main()