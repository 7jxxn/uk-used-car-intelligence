import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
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
from src.features import engineer_features
from src.preprocessing import (
    apply_bounds,
    build_preprocessor,
    compute_iqr_bounds,
)
from xgboost import XGBClassifier


def run_classification(df: pd.DataFrame):
  print("\n================ 1. CLASSIFICATION TASK ================")
  # تقسيم السعر لـ 3 فئات متوازنة (0: Budget, 1: Mid-Range, 2: Luxury)
  # ثم حذف عمود السعر تماماً من المدخلات لمنع Target Leakage
  df["price_tier"] = pd.qcut(df[TARGET], q=3, labels=[0, 1, 2]).astype(int)

  feature_cols = (
      NUMERIC_FEATURES + HIGH_CARDINALITY_FEATURES + LOW_CARDINALITY_FEATURES
  )
  X = df[feature_cols].copy()
  y = df["price_tier"].copy()

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
  )

  # معالجة Outliers للمدخلات فقط (منعاً لتسريب بيانات التست)
  feat_outliers = [c for c in OUTLIER_COLUMNS if c != TARGET]
  bounds = compute_iqr_bounds(X_train, feat_outliers)
  X_train = apply_bounds(X_train, bounds)
  X_test = apply_bounds(X_test, bounds)

  models = {
      "Logistic Regression": (
          LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
          {"model__C": [0.1, 1.0, 10.0]},
      ),
      "Decision Tree": (
          DecisionTreeClassifier(random_state=RANDOM_STATE),
          {"model__max_depth": [6, 10, 14, None], "model__min_samples_leaf": [1, 5, 10]},
      ),
      "AdaBoost": (
          AdaBoostClassifier(
              estimator=DecisionTreeClassifier(max_depth=3),
              random_state=RANDOM_STATE,
          ),
          {"model__n_estimators": [50, 100], "model__learning_rate": [0.1, 0.5, 1.0]},
      ),
      "XGBoost": (
          XGBClassifier(
              random_state=RANDOM_STATE, n_jobs=4, eval_metric="mlogloss"
          ),
          {
              "model__n_estimators": [150, 300],
              "model__max_depth": [4, 7],
              "model__learning_rate": [0.05, 0.1],
          },
      ),
  }

  results = []
  best_f1 = -1
  best_pipe = None
  best_name = ""

  for name, (model, param_dist) in models.items():
    print(f"Training {name} Classifier...")
    pipe = Pipeline(
        steps=[("preprocess", build_preprocessor()), ("model", model)]
    )
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=3,
        cv=5,
        scoring="f1_weighted",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)

    estimator = search.best_estimator_
    t1 = time.time()
    y_pred = estimator.predict(X_test)
    infer_time = round(time.time() - t1, 4)
    y_prob = estimator.predict_proba(X_test)

    acc = round(accuracy_score(y_test, y_pred), 4)
    prec = round(precision_score(y_test, y_pred, average="weighted"), 4)
    rec = round(recall_score(y_test, y_pred, average="weighted"), 4)
    f1 = round(f1_score(y_test, y_pred, average="weighted"), 4)
    auc = round(
        roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"), 4
    )

    safe_name = name.lower().replace(" ", "_")
    indiv_path = MODELS_DIR / f"clf_{safe_name}.pkl"
    joblib.dump(estimator, indiv_path)
    size_mb = round(os.path.getsize(indiv_path) / (1024 * 1024), 2)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision (W)": prec,
        "Recall (W)": rec,
        "F1-Score (W)": f1,
        "ROC-AUC (OvR)": auc,
        "Train Time (s)": train_time,
        "Inference Time (s)": infer_time,
        "Size (MB)": size_mb,
    })

    if f1 > best_f1:
      best_f1 = f1
      best_pipe = estimator
      best_name = name

  res_df = pd.DataFrame(results).sort_values("F1-Score (W)", ascending=False)
  res_df.to_csv(MODELS_DIR / "clf_comparison.csv", index=False)
  joblib.dump(best_pipe, MODELS_DIR / "best_clf_pipeline.pkl")
  print("\nClassification Comparison:\n", res_df.to_string(index=False))
  print(f"Saved best classifier ({best_name}) -> best_clf_pipeline.pkl")


def run_clustering(df: pd.DataFrame):
  print("\n================ 2. CLUSTERING TASK ================")
  # استبعاد السعر والفئة السعرية تماماً من المدخلات
  feature_cols = (
      NUMERIC_FEATURES + HIGH_CARDINALITY_FEATURES + LOW_CARDINALITY_FEATURES
  )
  X = df[feature_cols].copy()

  # استخدام Preprocessor بدون TargetEncoder (عشان مفيش Target في الـ Clustering!)
  from sklearn.compose import ColumnTransformer
  from sklearn.impute import SimpleImputer
  from sklearn.preprocessing import OneHotEncoder, StandardScaler

  clust_preprocessor = ColumnTransformer(transformers=[
      (
          "num",
          Pipeline([
              ("imp", SimpleImputer(strategy="median")),
              ("sc", StandardScaler()),
          ]),
          NUMERIC_FEATURES,
      ),
      (
          "cat",
          Pipeline([
              ("imp", SimpleImputer(strategy="most_frequent")),
              ("ohe", OneHotEncoder(handle_unknown="ignore")),
          ]),
          LOW_CARDINALITY_FEATURES,
      ),
  ])

  X_trans = clust_preprocessor.fit_transform(X)
  if hasattr(X_trans, "toarray"):
    X_trans = X_trans.toarray()

  # 1. تحليل Elbow & Silhouette لاختيار أفضل عدد K (من 2 لـ 6) على عينة 10,000 صف للسرعة
  rng = np.random.RandomState(RANDOM_STATE)
  sample_idx = rng.choice(len(X_trans), size=min(10000, len(X_trans)), replace=False)
  X_sample = X_trans[sample_idx]

  k_records = []
  best_k = 3
  best_sil = -1

  for k in range(2, 7):
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_sample)
    sil = round(silhouette_score(X_sample, labels), 4)
    db = round(davies_bouldin_score(X_sample, labels), 4)
    ch = round(calinski_harabasz_score(X_sample, labels), 2)
    k_records.append({
        "K": k,
        "Inertia": round(km.inertia_, 2),
        "Silhouette": sil,
        "Davies-Bouldin": db,
        "Calinski-Harabasz": ch,
    })
    if sil > best_sil:
      best_sil = sil
      best_k = k

  k_df = pd.DataFrame(k_records)
  k_df.to_csv(MODELS_DIR / "kmeans_elbow_silhouette.csv", index=False)
  print("\nK-Means++ Elbow & Silhouette Analysis:\n", k_df.to_string(index=False))

  # تدريب موديل K-Means++ النهائي على الداتا الكاملة بأفضل K وحفظه للتطبيق
  final_kmeans = Pipeline(steps=[
      ("preprocess", clust_preprocessor),
      ("model", KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
  ])
  final_kmeans.fit(X)
  joblib.dump(final_kmeans, MODELS_DIR / "best_clustering_pipeline.pkl")

  # 2. مقارنة K-Means++ vs Hierarchical Clustering على عينة ممثلة (4,000 صف)
  hier_idx = rng.choice(len(X_trans), size=min(4000, len(X_trans)), replace=False)
  X_hier = X_trans[hier_idx]

  comp_records = []
  for algo_name, algo in [
      ("K-Means++", KMeans(n_clusters=best_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)),
      ("Hierarchical (Ward)", AgglomerativeClustering(n_clusters=best_k, linkage="ward")),
  ]:
    t0 = time.time()
    lbls = algo.fit_predict(X_hier)
    t_elapsed = round(time.time() - t0, 2)
    comp_records.append({
        "Algorithm": algo_name,
        "Clusters (K)": best_k,
        "Silhouette": round(silhouette_score(X_hier, lbls), 4),
        "Davies-Bouldin": round(davies_bouldin_score(X_hier, lbls), 4),
        "Calinski-Harabasz": round(calinski_harabasz_score(X_hier, lbls), 2),
        "Time (s)": t_elapsed,
    })

  comp_df = pd.DataFrame(comp_records)
  comp_df.to_csv(MODELS_DIR / "clustering_comparison.csv", index=False)
  print("\nClustering Algorithm Comparison:\n", comp_df.to_string(index=False))
  print(f"Saved K-Means++ (K={best_k}) -> best_clustering_pipeline.pkl")


def main():
  df = pd.read_csv(RAW_DATA_PATH).drop_duplicates().reset_index(drop=True)
  df = engineer_features(df)
  MODELS_DIR.mkdir(parents=True, exist_ok=True)
  run_classification(df)
  run_clustering(df)


if __name__ == "__main__":
  main()