import category_encoders as ce
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from src.config import (
    HIGH_CARDINALITY_FEATURES,
    LOW_CARDINALITY_FEATURES,
    MODELS_DIR,
    NUMERIC_FEATURES,
    OUTLIER_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
)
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


def eval_cv_mae(pipe, X, y_log, cv):
  maes = []
  for tr_idx, va_idx in cv.split(X):
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y_log.iloc[tr_idx], y_log.iloc[va_idx]
    pipe.fit(X_tr, y_tr)
    preds = inverse_log_transform(pipe.predict(X_va))
    maes.append(mean_absolute_error(inverse_log_transform(y_va), preds))
  return round(float(np.mean(maes)), 2), round(float(np.std(maes)), 2)


def main():
  print("Running Controlled Experiments (E01 - E09)...", flush=True)
  df_raw = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
  df = engineer_features(df_raw)

  all_features = (
      NUMERIC_FEATURES + HIGH_CARDINALITY_FEATURES + LOW_CARDINALITY_FEATURES
  )
  X = df[all_features].copy()
  y = df[TARGET].copy()

  X_train, _, y_train_raw, _ = train_test_split(
      X, y, test_size=0.2, random_state=RANDOM_STATE
  )
  y_train_log = log_transform_target(y_train_raw)
  cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

  exp_records = []

  # E01: Missing Values
  print("Running E01...", flush=True)
  for strat in ["median", "mean"]:
    pipe = Pipeline([
        ("prep", build_preprocessor(scaler_type="standard", num_strategy=strat)),
        ("model", XGBRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=4, verbosity=0)),
    ])
    mae, std = eval_cv_mae(pipe, X_train, y_train_log, cv)
    exp_records.append({
        "Exp": "E01: Missing Values",
        "Variant": f"SimpleImputer ({strat})",
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E02: Outliers
  print("Running E02...", flush=True)
  bounds = compute_iqr_bounds(X_train, [c for c in OUTLIER_COLUMNS if c != TARGET])
  X_train_capped = apply_bounds(X_train, bounds)
  for label, X_data in [("Retain Raw Outliers", X_train), ("IQR Winsorization (1.5x)", X_train_capped)]:
    pipe = Pipeline([("prep", build_preprocessor()), ("model", Ridge(random_state=RANDOM_STATE))])
    mae, std = eval_cv_mae(pipe, X_data, y_train_log, cv)
    exp_records.append({
        "Exp": "E02: Outliers",
        "Variant": label,
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E03: Scaling
  print("Running E03...", flush=True)
  for sc in ["none", "standard", "minmax"]:
    pipe = Pipeline([("prep", build_preprocessor(scaler_type=sc)), ("model", Ridge(random_state=RANDOM_STATE))])
    mae, std = eval_cv_mae(pipe, X_train, y_train_log, cv)
    exp_records.append({
        "Exp": "E03: Scaling",
        "Variant": f"Scaler: {sc}",
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E04: Features
  print("Running E04...", flush=True)
  orig_num = ["year", "mileage", "tax", "mpg", "engineSize"]
  orig_high = ["model"]
  orig_low = ["brand", "transmission", "fuelType"]
  orig_prep = ColumnTransformer([
      ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), orig_num),
      ("te", ce.TargetEncoder(smoothing=10), orig_high),
      ("ohe", OneHotEncoder(handle_unknown="ignore"), orig_low),
  ])
  for label, prep_obj, X_in in [
      ("Original Features (9 cols)", orig_prep, df_raw.loc[X_train.index, orig_num + orig_high + orig_low]),
      ("With Engineered Features (12 cols)", build_preprocessor(), X_train),
  ]:
    pipe = Pipeline([
        ("prep", prep_obj),
        ("model", XGBRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=4, verbosity=0)),
    ])
    mae, std = eval_cv_mae(pipe, X_in, y_train_log, cv)
    exp_records.append({
        "Exp": "E04: Features",
        "Variant": label,
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E05: PCA
  print("Running E05...", flush=True)
  for label, steps in [
      ("Without PCA", [("prep", build_preprocessor()), ("model", Ridge())]),
      ("With PCA (0.95 variance)", [("prep", build_preprocessor()), ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)), ("model", Ridge())]),
  ]:
    pipe = Pipeline(steps)
    mae, std = eval_cv_mae(pipe, X_train, y_train_log, cv)
    exp_records.append({
        "Exp": "E05: PCA",
        "Variant": label,
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E06: Model Tuning
  print("Running E06...", flush=True)
  for label, xgb_model in [
      ("XGBoost (Default)", XGBRegressor(random_state=RANDOM_STATE, n_jobs=4, verbosity=0)),
      ("XGBoost (Tuned: depth=7, lr=0.08, n=300)", XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.08, subsample=0.8, random_state=RANDOM_STATE, n_jobs=4, verbosity=0)),
  ]:
    pipe = Pipeline([("prep", build_preprocessor()), ("model", xgb_model)])
    mae, std = eval_cv_mae(pipe, X_train, y_train_log, cv)
    exp_records.append({
        "Exp": "E06: Model Tuning",
        "Variant": label,
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E07: Ensemble
  print("Running E07...", flush=True)
  for label, est in [
      ("Single Decision Tree (depth=6)", DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE)),
      ("AdaBoost (50 trees, depth=6)", AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=6), n_estimators=50, random_state=RANDOM_STATE)),
  ]:
    pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
    mae, std = eval_cv_mae(pipe, X_train, y_train_log, cv)
    exp_records.append({
        "Exp": "E07: Ensemble",
        "Variant": label,
        "Metric": "5-Fold MAE (£)",
        "Value": f"{mae} ± {std}",
    })

  # E08 & E09: Clustering (بدون TargetEncoder)
  print("Running E08 & E09...", flush=True)
  prep_clust = ColumnTransformer([
      ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC_FEATURES),
      ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), LOW_CARDINALITY_FEATURES),
  ])
  X_sample = prep_clust.fit_transform(X_train.iloc[:4000])
  if hasattr(X_sample, "toarray"):
    X_sample = X_sample.toarray()

  for init_method in ["random", "k-means++"]:
    sils, inertias = [], []
    for seed in [10, 20, 42]:
      km = KMeans(n_clusters=2, init=init_method, n_init=1, random_state=seed)
      lbls = km.fit_predict(X_sample)
      sils.append(silhouette_score(X_sample, lbls))
      inertias.append(km.inertia_)
    exp_records.append({
        "Exp": "E08: Initialization",
        "Variant": f"K-Means ({init_method}, 3 runs)",
        "Metric": "Silhouette / Inertia",
        "Value": f"{np.mean(sils):.4f} / {np.mean(inertias):.0f}",
    })

  for algo_name, algo in [
      ("K-Means++ (K=2)", KMeans(n_clusters=2, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
      ("Hierarchical Ward (K=2)", AgglomerativeClustering(n_clusters=2, linkage="ward")),
  ]:
    lbls = algo.fit_predict(X_sample)
    sil = silhouette_score(X_sample, lbls)
    exp_records.append({
        "Exp": "E09: Clustering",
        "Variant": algo_name,
        "Metric": "Silhouette Score",
        "Value": f"{sil:.4f}",
    })

  exp_df = pd.DataFrame(exp_records)
  MODELS_DIR.mkdir(parents=True, exist_ok=True)
  exp_df.to_csv(MODELS_DIR / "experiments_e01_e09.csv", index=False)
  print("\n================ EXPERIMENTS E01 - E09 RESULTS ================")
  print(exp_df.to_string(index=False))


if __name__ == "__main__":
  main()