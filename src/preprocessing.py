import category_encoders as ce
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from src.config import (
    HIGH_CARDINALITY_FEATURES,
    LOW_CARDINALITY_FEATURES,
    NUMERIC_FEATURES,
    OUTLIER_IQR_MULTIPLIER,
)


def compute_iqr_bounds(
    df: pd.DataFrame, columns: list, multiplier: float = OUTLIER_IQR_MULTIPLIER
) -> dict:
  bounds = {}
  for col in columns:
    if col in df.columns:
      q1 = df[col].quantile(0.25)
      q3 = df[col].quantile(0.75)
      iqr = q3 - q1
      bounds[col] = (q1 - multiplier * iqr, q3 + multiplier * iqr)
  return bounds


def apply_bounds(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
  out = df.copy()
  for col, (lower, upper) in bounds.items():
    if col in out.columns:
      out[col] = out[col].clip(lower=lower, upper=upper)
  return out


def build_preprocessor(
    scaler_type: str = "standard", num_strategy: str = "median"
) -> ColumnTransformer:
  """
    Reproducible ColumnTransformer handling imputation, scaling, and encoding.
    Supports switching scaler_type ('standard', 'minmax', 'none') and
    num_strategy ('median', 'mean') for controlled experiments (E01, E03).
    """
  if scaler_type == "standard":
    scaler = StandardScaler()
  elif scaler_type == "minmax":
    scaler = MinMaxScaler()
  else:
    scaler = "passthrough"

  num_pipeline = Pipeline(steps=[
      ("imputer", SimpleImputer(strategy=num_strategy)),
      ("scaler", scaler),
  ])

  high_card_pipeline = Pipeline(steps=[
      ("imputer", SimpleImputer(strategy="most_frequent")),
      ("target_enc", ce.TargetEncoder(smoothing=10)),
  ])

  low_card_pipeline = Pipeline(steps=[
      ("imputer", SimpleImputer(strategy="most_frequent")),
      ("onehot", OneHotEncoder(handle_unknown="ignore")),
  ])

  return ColumnTransformer(
      transformers=[
          ("num", num_pipeline, NUMERIC_FEATURES),
          ("target_enc", high_card_pipeline, HIGH_CARDINALITY_FEATURES),
          ("onehot", low_card_pipeline, LOW_CARDINALITY_FEATURES),
      ]
  )