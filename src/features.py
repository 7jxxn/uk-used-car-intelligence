import numpy as np
import pandas as pd
from src.config import CURRENT_YEAR, LUXURY_BRANDS


def add_luxury_flag(brand_series: pd.Series) -> pd.Series:
  """Binary flag: 1 if the brand is in our curated luxury-brand list, else 0."""
  return brand_series.astype(str).str.lower().str.strip().isin(LUXURY_BRANDS).astype(int)


def add_car_age(
    year_series: pd.Series, current_year: int = CURRENT_YEAR
) -> pd.Series:
  """Manufacturing year -> car age in years."""
  return (current_year - year_series).clip(lower=0)


def add_miles_per_year(
    mileage: pd.Series, car_age: pd.Series
) -> pd.Series:
  """Miles driven per year of ownership."""
  safe_age = car_age.clip(lower=1)
  return (mileage / safe_age).round(1)


def add_efficiency_score(mpg: pd.Series, engine_size: pd.Series) -> pd.Series:
  """Engine efficiency proxy: MPG divided by engine displacement."""
  safe_engine = engine_size.replace(0, np.nan).fillna(engine_size.median())
  return (mpg / safe_engine).round(2)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
  """
    Applies engineered features to raw UK used cars dataframe.
    """
  out = df.copy()

  # تنظيف الأصفار غير المنطقية في سعة الموتور (عشان متبوظش الحسابات)
  if "engineSize" in out.columns:
    out["engineSize"] = out["engineSize"].replace(0, np.nan)

  out["is_luxury"] = add_luxury_flag(out["brand"])
  out["car_age"] = add_car_age(out["year"])
  out["miles_per_year"] = add_miles_per_year(out["mileage"], out["car_age"])
  out["efficiency_score"] = add_efficiency_score(out["mpg"], out["engineSize"])
  return out


def log_transform_target(y: pd.Series) -> pd.Series:
  """log1p transform — stabilizes variance on the right-skewed price target."""
  return np.log1p(y)


def inverse_log_transform(y_log) -> np.ndarray:
  """Inverse of log_transform_target, for turning predictions back into GBP (£)."""
  return np.expm1(y_log)