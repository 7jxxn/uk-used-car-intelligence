import os
import pandas as pd

brand_files = [
    "audi.csv",
    "bmw.csv",
    "ford.csv",
    "hyundi.csv",
    "merc.csv",
    "skoda.csv",
    "toyota.csv",
    "vauxhall.csv",
    "VW.CSV",
]

folder_path = "data/raw"
dfs = []

for file_name in brand_files:
  file_path = os.path.join(folder_path, file_name)
  df = pd.read_csv(file_path)
  df.rename(columns={"tax(£)": "tax"}, inplace=True)
  df.columns = df.columns.str.strip()
  for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

  brand_name = os.path.splitext(file_name)[0].lower()
  if brand_name == "hyundi":
    brand_name = "hyundai"
  elif brand_name == "vw":
    brand_name = "volkswagen"
  elif brand_name == "merc":
    brand_name = "mercedes"

  df["brand"] = brand_name
  dfs.append(df)

full_df = pd.concat(dfs, ignore_index=True)
print("Done! Final Shape:", full_df.shape)
print("Columns:", list(full_df.columns))
full_df.to_csv("data/uk_used_cars.csv", index=False)