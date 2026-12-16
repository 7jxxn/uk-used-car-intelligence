# UK Used Car Marketplace Intelligence System

An end-to-end multi-task Machine Learning platform for used car valuation, price-tier classification, and market segmentation, built on **99,187 UK automotive listings** across 9 manufacturers.

## Key Capabilities
- **Regression Valuation (£):** Predicts fair market price using tuned XGBoost (`MAE = £1,138.66`), AdaBoost, Decision Tree, and Linear Regression pipelines with SHAP waterfall explainability.
- **Price-Tier Classification:** Classifies vehicles into `Budget`, `Mid-Range`, and `Luxury` tiers (`90.52% Accuracy`, `0.9834 ROC-AUC`) with interactive dynamic threshold tuning.
- **Market Segmentation (Clustering):** Unsupervised `K-Means++` clustering (`K = 2`) compared against Hierarchical Agglomerative Clustering.
- **Controlled Ablation Studies (E01–E09):** Systematic 5-fold cross-validated evaluation covering imputation, IQR outlier capping, scaling, engineered features, PCA, tuning, and ensembles.
- **Interactive Streamlit Web App:** Multi-tab interface supporting single-car appraisal, validated batch CSV prediction, 8-chart interactive EDA, and experiment benchmarks.

## Project Structure
```text
├── app.py                 # Streamlit multi-task web application
├── merge_data.py          # Multi-brand dataset consolidation script
├── requirements.txt       # Python dependencies
├── data/
│   └── sample_eda.csv     # Representative sample for cloud EDA visuals
├── models/                # Trained pipelines (.pkl) & benchmark metrics (.csv)
└── src/
    ├── config.py          # Feature definitions, paths & constants
    ├── features.py        # Domain feature engineering & target transforms
    ├── preprocessing.py   # Leak-free ColumnTransformer & IQR bounds
    ├── train.py           # Regression training & hyperparameter tuning
    ├── train_clf_clust.py # Classification & clustering pipelines
    ├── experiments.py     # Controlled experiments (E01–E09)
    └── evaluate.py        # Evaluation metrics & diagnostic plots
```
## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py