import os
import sys
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from src.config import (
    CURRENT_YEAR,
    HIGH_CARDINALITY_FEATURES,
    LOW_CARDINALITY_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
)
from src.features import engineer_features, inverse_log_transform

FEATURE_COLS = (
    NUMERIC_FEATURES + HIGH_CARDINALITY_FEATURES + LOW_CARDINALITY_FEATURES
)
CLASS_NAMES = ["Budget (< £13.5k)", "Mid-Range (£13.5k - £21.5k)", "Luxury (> £21.5k)"]


# -----------------------------------------------------------------------------
# CACHED ARTIFACTS & DATA LOADERS
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_all_models():
  models = {"reg": {}, "clf": {}, "clust": None}

  # Regression models
  reg_files = {
      "Best Pipeline (Auto)": MODEL_PATH,
      "XGBoost": MODELS_DIR / "reg_xgboost.pkl",
      "Random Forest": MODELS_DIR / "reg_random_forest.pkl",
      "AdaBoost": MODELS_DIR / "reg_adaboost.pkl",
      "Decision Tree": MODELS_DIR / "reg_decision_tree.pkl",
      "Linear Regression": MODELS_DIR / "reg_linear_regression.pkl",
  }
  for label, path in reg_files.items():
    if path.exists():
      models["reg"][label] = joblib.load(path)

  # Classification models
  clf_files = {
      "XGBoost Classifier": MODELS_DIR / "clf_xgboost.pkl",
      "Decision Tree Classifier": MODELS_DIR / "clf_decision_tree.pkl",
      "AdaBoost Classifier": MODELS_DIR / "clf_adaboost.pkl",
      "Logistic Regression": MODELS_DIR / "clf_logistic_regression.pkl",
  }
  for label, path in clf_files.items():
    if path.exists():
      models["clf"][label] = joblib.load(path)

  # Clustering model
  clust_path = MODELS_DIR / "best_clustering_pipeline.pkl"
  if clust_path.exists():
    models["clust"] = joblib.load(clust_path)

  return models


@st.cache_data(show_spinner=False)
def load_tables():
  tables = {}
  paths = {
      "reg": METRICS_PATH,
      "clf": MODELS_DIR / "clf_comparison.csv",
      "clust": MODELS_DIR / "clustering_comparison.csv",
      "elbow": MODELS_DIR / "kmeans_elbow_silhouette.csv",
      "exp": MODELS_DIR / "experiments_e01_e09.csv",
  }
  for key, p in paths.items():
    tables[key] = pd.read_csv(p) if p.exists() else None
  return tables


@st.cache_data(show_spinner=False)
def load_dataset_sample():
  sample_path = RAW_DATA_PATH.parent / "sample_eda.csv"
  target_path = RAW_DATA_PATH if RAW_DATA_PATH.exists() else sample_path
  if not target_path.exists():
    return None
  df = pd.read_csv(target_path).drop_duplicates().reset_index(drop=True)
  return engineer_features(df)


# -----------------------------------------------------------------------------
# HELPERS & INPUT VALIDATION
# -----------------------------------------------------------------------------
def generate_smart_insights(
    car_age: int,
    mileage: float,
    miles_per_year: float,
    is_luxury: bool,
    mpg: float,
) -> List[Dict[str, str]]:
  insights = []
  if miles_per_year < 6000:
    insights.append({
        "type": "positive",
        "title": "Low Annual Mileage",
        "text": f"Averaging ~{miles_per_year:,.0f} miles/yr, well below the UK average of 7,500–10,000 miles/yr.",
    })
  elif miles_per_year > 15000:
    insights.append({
        "type": "warning",
        "title": "High Highway Usage",
        "text": f"Averaging ~{miles_per_year:,.0f} miles/yr suggests heavy motorway mileage, accelerating wear.",
    })

  if is_luxury:
    insights.append({
        "type": "info",
        "title": "Premium / Luxury Segment",
        "text": "Luxury marques command stronger residual prestige and higher baseline valuation.",
    })

  if mpg >= 55:
    insights.append({
        "type": "positive",
        "title": "High Fuel Economy",
        "text": f"{mpg:.1f} MPG places this vehicle in an economical running-cost bracket.",
    })

  if car_age <= 4:
    insights.append({
        "type": "positive",
        "title": "Modern Fleet Window",
        "text": "Recent model year retains strong buyer demand and modern safety/emissions compliance.",
    })
  elif car_age >= 12:
    insights.append({
        "type": "warning",
        "title": "Mature Vehicle Curve",
        "text": "Vehicles 12+ years old depreciate primarily based on mechanical condition and MOT history.",
    })
  return insights


def calculate_depreciation_forecast(current_price: float) -> pd.DataFrame:
  years = [CURRENT_YEAR + i for i in range(6)]
  rates = [1.0, 0.88, 0.78, 0.70, 0.63, 0.57]
  return pd.DataFrame({
      "Year": years,
      "Projected Valuation (£)": [round(current_price * r, -1) for r in rates],
      "Retained Value (%)": [f"{r*100:.0f}%" for r in rates],
  })


def validate_and_prepare_batch(df_raw: pd.DataFrame):
  required_cols = [
      "brand",
      "model",
      "year",
      "transmission",
      "mileage",
      "fuelType",
      "tax",
      "mpg",
      "engineSize",
  ]
  df = df_raw.copy()
  df.columns = df.columns.str.strip()
  df.rename(columns={"tax(£)": "tax"}, inplace=True)

  missing = [c for c in required_cols if c not in df.columns]
  if missing:
    return None, f"Missing required columns: {', '.join(missing)}"

  if len(df) == 0:
    return None, "Uploaded CSV file is empty."

  # Safe type coercion for corrupted/dirty rows
  numeric_raw = ["year", "mileage", "tax", "mpg", "engineSize"]
  for col in numeric_raw:
    df[col] = pd.to_numeric(df[col], errors="coerce")

  df["year"] = df["year"].fillna(df["year"].median() if df["year"].notna().any() else 2018)
  df["mileage"] = df["mileage"].fillna(df["mileage"].median() if df["mileage"].notna().any() else 30000).clip(lower=0)
  df["tax"] = df["tax"].fillna(145).clip(lower=0)
  df["mpg"] = df["mpg"].fillna(50.0).clip(lower=1)
  df["engineSize"] = df["engineSize"].replace(0, np.nan).fillna(1.6).clip(lower=0.5)

  for col in ["brand", "model", "transmission", "fuelType"]:
    df[col] = df[col].fillna("Unknown").astype(str).str.strip()

  engineered = engineer_features(df)
  return engineered, None


# -----------------------------------------------------------------------------
# CUSTOM GLASSMORPHISM CSS
# -----------------------------------------------------------------------------
def inject_custom_css():
  st.markdown(
      """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    :root {
        --bg-main: #0b0f17;
        --bg-card: rgba(22, 31, 48, 0.65);
        --border-glass: rgba(255, 255, 255, 0.08);
        --border-glass-bright: rgba(255, 255, 255, 0.18);
    }
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #f3f4f6;
    }
    .stApp {
        background-color: var(--bg-main);
        background-image:
            radial-gradient(at 0% 0%, rgba(15, 118, 110, 0.14) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(99, 102, 241, 0.12) 0px, transparent 50%);
    }
    .hero-container {
        background: linear-gradient(135deg, rgba(15, 118, 110, 0.22) 0%, rgba(99, 102, 241, 0.16) 100%);
        border: 1px solid var(--border-glass-bright);
        border-radius: 20px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.5rem;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #2dd4bf 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .price-card-hero {
        background: linear-gradient(135deg, rgba(15, 118, 110, 0.45) 0%, rgba(17, 94, 89, 0.65) 100%);
        border: 1px solid rgba(45, 212, 191, 0.35);
        border-radius: 20px;
        padding: 1.6rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .price-card-value { font-size: 2.8rem; font-weight: 800; color: #ffffff; }
    .stat-card {
        background: rgba(22, 31, 48, 0.6);
        border: 1px solid var(--border-glass);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
    }
    .stat-value { font-size: 1.35rem; font-weight: 800; color: #f9fafb; }
    .stat-label { font-size: 0.75rem; text-transform: uppercase; color: #9ca3af; margin-top: 0.2rem; }
    .insight-card {
        background: rgba(30, 41, 59, 0.6);
        border-left: 4px solid #6366f1;
        border-radius: 0 12px 12px 0;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }
    .insight-card.positive { border-left-color: #10b981; }
    .insight-card.warning { border-left-color: #f59e0b; }
    </style>
    """,
      unsafe_allow_html=True,
  )


# -----------------------------------------------------------------------------
# MAIN APPLICATION
# -----------------------------------------------------------------------------
def main():
  st.set_page_config(
      page_title="UK Used Car Intelligence System",
      page_icon="🚗",
      layout="wide",
      initial_sidebar_state="expanded",
  )
  inject_custom_css()

  models = load_all_models()
  tables = load_tables()
  df_eda = load_dataset_sample()

  if not models["reg"]:
    st.error("No trained models found in `models/`. Run `python -m src.train` first.")
    st.stop()

  # Extract best MAE
  mae_val = 1138.0
  if tables["reg"] is not None and "MAE" in tables["reg"].columns:
    mae_val = float(tables["reg"]["MAE"].min())

  # ---------------------------------------------------------------------------
  # SIDEBAR
  # ---------------------------------------------------------------------------
  with st.sidebar:
    st.markdown("## 🚗 UK Car Intelligence")
    st.caption("End-to-End Multi-Task ML System")
    st.divider()

    selected_reg_name = st.selectbox(
        "Regression Model",
        options=list(models["reg"].keys()),
        index=0,
    )
    selected_clf_name = (
        st.selectbox(
            "Classification Model",
            options=list(models["clf"].keys()),
            index=0,
        )
        if models["clf"]
        else None
    )

    st.divider()
    st.markdown("### 📊 Best Benchmarks")
    c1, c2 = st.columns(2)
    with c1:
      st.markdown(
          f'<div class="stat-card"><div class="stat-value" style="color:#2dd4bf;">£{mae_val:,.0f}</div><div class="stat-label">Reg MAE</div></div>',
          unsafe_allow_html=True,
      )
    with c2:
      best_acc = (
          f"{tables['clf']['Accuracy'].max()*100:.1f}%"
          if tables["clf"] is not None
          else "90.5%"
      )
      st.markdown(
          f'<div class="stat-card"><div class="stat-value" style="color:#818cf8;">{best_acc}</div><div class="stat-label">Clf Acc</div></div>',
          unsafe_allow_html=True,
      )

    st.divider()
    st.caption("Dataset: 99,187 UK Used Car Listings across 9 Manufacturers.")

  # ---------------------------------------------------------------------------
  # HERO HEADER
  # ---------------------------------------------------------------------------
  st.markdown(
      """
      <div class="hero-container">
          <div class="hero-title">UK Used Car Marketplace Intelligence System</div>
          <div style="color:#9ca3af; font-size:0.98rem;">
              Multi-task machine learning platform integrating Regression valuation, Price-Tier Classification,
              Unsupervised K-Means++ Market Segmentation, and SHAP Explainability.
          </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  tab_pred, tab_batch, tab_eda, tab_exp = st.tabs([
      "🔮 Multi-Task Appraiser",
      "📂 Batch CSV Prediction",
      "📈 Dataset Exploration (EDA)",
      "🧪 Benchmarks & Experiments (E01–E09)",
  ])

  # ===========================================================================
  # TAB 1: SINGLE VEHICLE MULTI-TASK PREDICTION
  # ===========================================================================
  with tab_pred:
    st.markdown("### 🚘 Configure Vehicle Specifications")

    brands_list = (
        sorted(df_eda["brand"].unique().tolist())
        if df_eda is not None
        else ["audi", "bmw", "ford", "hyundai", "mercedes", "skoda", "toyota", "vauxhall", "volkswagen"]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
      brand = st.selectbox("Manufacturer (Brand)", options=brands_list, index=0)
      if df_eda is not None:
        brand_models = sorted(df_eda[df_eda["brand"] == brand]["model"].unique().tolist())
      else:
        brand_models = ["A3", "A4", "3 Series", "Focus", "Golf", "C Class"]
      model_name = st.selectbox("Model", options=brand_models, index=0)
      year = st.number_input("Manufacturing Year", min_value=1995, max_value=CURRENT_YEAR, value=2019)

    with col2:
      mileage = st.number_input("Mileage (Miles)", min_value=0, max_value=350000, value=28000, step=1000)
      transmission = st.selectbox("Transmission", options=["Automatic", "Semi-Auto", "Manual"])
      fuel_type = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "Hybrid", "Electric", "Other"])

    with col3:
      engine_size = st.number_input("Engine Size (Liters)", min_value=0.6, max_value=6.5, value=2.0, step=0.1)
      mpg = st.number_input("Fuel Economy (MPG)", min_value=10.0, max_value=200.0, value=48.5, step=0.5)
      tax = st.number_input("Annual Road Tax (£)", min_value=0, max_value=600, value=145, step=5)

    raw_row = pd.DataFrame([{
        "brand": brand,
        "model": model_name,
        "year": year,
        "transmission": transmission,
        "mileage": mileage,
        "fuelType": fuel_type,
        "tax": tax,
        "mpg": mpg,
        "engineSize": engine_size,
    }])

    eng_row = engineer_features(raw_row)
    X_in = eng_row[FEATURE_COLS]

    # Predictions
    reg_pipe = models["reg"][selected_reg_name]
    pred_price = float(inverse_log_transform(reg_pipe.predict(X_in))[0])

    st.divider()
    res_l, res_r = st.columns([1.15, 1], gap="large")

    with res_l:
      st.markdown(
          f"""
          <div class="price-card-hero">
              <div style="font-size:0.8rem; text-transform:uppercase; color:#99f6e4; letter-spacing:0.1em;">
                  Estimated Market Valuation ({selected_reg_name})
              </div>
              <div class="price-card-value">£{pred_price:,.0f}</div>
              <div style="color:#ccfbf1; font-size:0.9rem; margin-top:0.4rem;">
                  Confidence Interval: £{max(pred_price - mae_val, 0):,.0f} – £{pred_price + mae_val:,.0f}
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )

      # Classification + Dynamic Threshold (Bonus #3)
      if selected_clf_name:
        clf_pipe = models["clf"][selected_clf_name]
        probs = clf_pipe.predict_proba(X_in)[0]
        pred_cls = int(np.argmax(probs))

        st.markdown("#### 🏷️ Price-Tier Classification & Dynamic Threshold")
        lux_thresh = st.slider(
            "Luxury Tier Probability Threshold (Dynamic Decision Tuning)",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        final_tier = (
            "Luxury (> £21.5k)"
            if probs[2] >= lux_thresh
            else CLASS_NAMES[pred_cls]
        )

        k1, k2, k3 = st.columns(3)
        k1.markdown(
            f'<div class="stat-card"><div class="stat-value" style="font-size:1.05rem; color:#2dd4bf;">{final_tier.split(" ")[0]}</div><div class="stat-label">Assigned Tier</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="stat-card"><div class="stat-value" style="font-size:1.05rem;">{probs[pred_cls]*100:.1f}%</div><div class="stat-label">Confidence</div></div>',
            unsafe_allow_html=True,
        )
        if models["clust"] is not None:
          cluster_id = int(models["clust"].predict(X_in)[0])
          seg_label = "High-Efficiency / Compact" if cluster_id == 0 else "Performance / Executive"
          k3.markdown(
              f'<div class="stat-card"><div class="stat-value" style="font-size:0.95rem; color:#818cf8;">Cluster {cluster_id}</div><div class="stat-label">{seg_label}</div></div>',
              unsafe_allow_html=True,
          )

      st.markdown("#### 🔧 Engineered Features")
      f1, f2, f3 = st.columns(3)
      f1.metric("Car Age", f"{int(eng_row['car_age'].iloc[0])} yrs")
      f2.metric("Miles / Year", f"{eng_row['miles_per_year'].iloc[0]:,.0f}")
      f3.metric("Efficiency Score", f"{eng_row['efficiency_score'].iloc[0]:.1f}")

    with res_r:
      st.markdown("#### 🧠 Smart Market Insights")
      insights = generate_smart_insights(
          int(eng_row["car_age"].iloc[0]),
          mileage,
          float(eng_row["miles_per_year"].iloc[0]),
          bool(eng_row["is_luxury"].iloc[0]),
          mpg,
      )
      for ins in insights:
        st.markdown(
            f'<div class="insight-card {ins["type"]}"><strong>{ins["title"]}</strong><br><small style="color:#9ca3af;">{ins["text"]}</small></div>',
            unsafe_allow_html=True,
        )

      st.markdown("#### 📉 5-Year Depreciation Curve")
      dep_df = calculate_depreciation_forecast(pred_price)
      fig_dep = px.line(dep_df, x="Year", y="Projected Valuation (£)", markers=True, template="plotly_dark")
      fig_dep.update_traces(line_color="#2dd4bf", line_width=3)
      fig_dep.update_layout(height=240, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
      st.plotly_chart(fig_dep, use_container_width=True)

    # SHAP Waterfall Explanation
    try:
      import matplotlib.pyplot as plt
      import shap

      prep = reg_pipe.named_steps.get("preprocess")
      mdl = reg_pipe.named_steps.get("model")
      if prep is not None and hasattr(mdl, "feature_importances_"):
        with st.expander("🔍 SHAP Feature Attribution (Why this price?)"):
          X_tr = prep.transform(X_in)
          if hasattr(X_tr, "toarray"):
            X_tr = X_tr.toarray()
          explainer = shap.TreeExplainer(mdl)
          sv = explainer(X_tr)
          fig_s, ax = plt.subplots(figsize=(8, 3.5))
          shap.plots.waterfall(sv[0], show=False)
          st.pyplot(fig_s, use_container_width=True)
    except Exception:
      pass

  # ===========================================================================
  # TAB 2: BATCH CSV PREDICTION WITH INPUT VALIDATION
  # ===========================================================================
  with tab_batch:
    st.markdown("### 📂 Batch Valuation & Segmentation (CSV Upload)")
    st.caption(
        "Upload any CSV containing vehicle records (`brand, model, year, transmission, mileage, fuelType, tax, mpg, engineSize`). "
        "Handles missing values, reordered columns, and unseen categories automatically."
    )

    uploaded_file = st.file_uploader("Upload Vehicle Inventory CSV", type=["csv"])
    if uploaded_file is not None:
      try:
        raw_upload = pd.read_csv(uploaded_file)
        prepared_df, err_msg = validate_and_prepare_batch(raw_upload)
        if err_msg:
          st.error(f"Validation Error: {err_msg}")
        else:
          X_batch = prepared_df[FEATURE_COLS]
          prepared_df["predicted_price_gbp"] = np.round(
              inverse_log_transform(models["reg"][selected_reg_name].predict(X_batch)), 2
          )
          if selected_clf_name:
            tier_ids = models["clf"][selected_clf_name].predict(X_batch)
            prepared_df["predicted_tier"] = [CLASS_NAMES[int(i)] for i in tier_ids]
          if models["clust"] is not None:
            prepared_df["market_cluster"] = models["clust"].predict(X_batch)

          st.success(f"Successfully processed {len(prepared_df):,} vehicles!")
          st.dataframe(prepared_df.head(50), use_container_width=True)
          st.download_button(
              "📥 Download Predictions CSV",
              data=prepared_df.to_csv(index=False).encode("utf-8"),
              file_name="batch_car_predictions.csv",
              mime="text/csv",
          )
      except Exception as e:
        st.error(f"Could not parse file: {e}")

  # ===========================================================================
  # TAB 3: DATASET EXPLORATION (8 REQUIRED VISUALIZATION TYPES)
  # ===========================================================================
  with tab_eda:
    st.markdown("### 📈 Exploratory Data Analysis (8 Visualization Types)")
    if df_eda is None:
      st.warning("Dataset `data/uk_used_cars.csv` not found.")
    else:
      sample_eda = df_eda.sample(min(5000, len(df_eda)), random_state=42)

      # Row 1: Histogram & Box Plot
      r1c1, r1c2 = st.columns(2)
      with r1c1:
        fig1 = px.histogram(sample_eda, x="price", nbins=50, title="1. Histogram: Price Distribution (£)", template="plotly_dark", color_discrete_sequence=["#2dd4bf"])
        st.plotly_chart(fig1, use_container_width=True)
      with r1c2:
        fig2 = px.box(sample_eda, x="brand", y="price", title="2. Box Plot: Price Spread & Outliers by Brand", template="plotly_dark", color="brand")
        fig2.update_layout(showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

      # Row 2: Bar Chart & Pie Chart
      r2c1, r2c2 = st.columns(2)
      with r2c1:
        brand_avg = df_eda.groupby("brand")["price"].mean().reset_index().sort_values("price", ascending=False)
        fig3 = px.bar(brand_avg, x="brand", y="price", title="3. Bar Chart: Average Price per Brand (£)", template="plotly_dark", color="price")
        st.plotly_chart(fig3, use_container_width=True)
      with r2c2:
        fuel_counts = df_eda["fuelType"].value_counts().reset_index()
        fuel_counts.columns = ["fuelType", "count"]
        fig4 = px.pie(fuel_counts, names="fuelType", values="count", title="4. Pie Chart: Fuel Type Market Share", template="plotly_dark", hole=0.35)
        st.plotly_chart(fig4, use_container_width=True)

     # Row 3: Line Chart & Area Chart
      r3c1, r3c2 = st.columns(2)
      with r3c1:
        yr_trend = df_eda[df_eda["year"] >= 2005].groupby("year")["price"].median().reset_index()
        fig5 = px.line(
            yr_trend,
            x="year",
            y="price",
            markers=True,
            title="5. Line Chart: Median Price Trend by Year",
            template="plotly_dark",
        )
        st.plotly_chart(fig5, use_container_width=True)
      with r3c2:
        yr_vol = df_eda[df_eda["year"] >= 2005].groupby("year").size().reset_index(name="listings")
        fig6 = px.area(
            yr_vol,
            x="year",
            y="listings",
            title="6. Area Chart: Cumulative Listing Volume by Year",
            template="plotly_dark",
        )
        st.plotly_chart(fig6, use_container_width=True)

      # Row 4: Scatter Plot & Bubble Chart
      r4c1, r4c2 = st.columns(2)
      with r4c1:
        fig7 = px.scatter(
            sample_eda,
            x="mileage",
            y="price",
            color="transmission",
            opacity=0.5,
            title="7. Scatter Plot: Mileage vs Price by Transmission",
            template="plotly_dark",
        )
        st.plotly_chart(fig7, use_container_width=True)
      with r4c2:
        bubble_df = (
            df_eda.groupby("brand")
            .agg(
                avg_mpg=("mpg", "mean"),
                avg_price=("price", "mean"),
                count=("price", "count"),
            )
            .reset_index()
        )
        fig8 = px.scatter(
            bubble_df,
            x="avg_mpg",
            y="avg_price",
            size="count",
            color="brand",
            title="8. Bubble Chart: Brand Efficiency vs Price (Size = Volume)",
            template="plotly_dark",
            size_max=45,
        )
        st.plotly_chart(fig8, use_container_width=True)

  # ===========================================================================
  # TAB 4: BENCHMARKS & CONTROLLED EXPERIMENTS (E01 - E09)
  # ===========================================================================
  with tab_exp:
    st.markdown("### 🏆 Multi-Task Model Comparison Tables")
    if tables["reg"] is not None:
      st.markdown("#### 1. Regression Models (Target: Price in £)")
      st.dataframe(tables["reg"], use_container_width=True, hide_index=True)

    if tables["clf"] is not None:
      st.markdown("#### 2. Classification Models (Target: 3 Price Tiers)")
      st.dataframe(tables["clf"], use_container_width=True, hide_index=True)

    if tables["clust"] is not None:
      st.markdown("#### 3. Clustering Algorithms & K-Selection")
      c_a, c_b = st.columns(2)
      with c_a:
        st.dataframe(tables["clust"], use_container_width=True, hide_index=True)
      with c_b:
        if tables["elbow"] is not None:
          st.dataframe(tables["elbow"], use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### 🧪 Controlled Ablation Experiments (E01 – E09)")
    if tables["exp"] is not None:
      st.dataframe(tables["exp"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
  main()