import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import joblib
import os

# === Load Data ===
df = pd.read_excel("data/zomato_data.xlsx")

# === Detect column names automatically ===
def get_col(df, possible_names):
    for p in possible_names:
        if p in df.columns:
            return p
        for c in df.columns:
            if p.lower() in c.lower():
                return c
    return None

col_city = get_col(df, ["city", "location", "place"])
col_cuisine = get_col(df, ["cuisines", "cuisine", "type"])
col_cost = get_col(df, ["average_cost_for_two", "avg_cost_for_two", "cost_for_two"])
col_rating = get_col(df, ["aggregate_rating", "rating"])

print(f"✅ Detected columns — City: {col_city}, Cuisine: {col_cuisine}, Cost: {col_cost}, Rating: {col_rating}")

# === Clean Data ===
df[col_city] = df[col_city].astype(str).str.strip()
df[col_cuisine] = df[col_cuisine].astype(str).str.split(",").str[0].str.strip()
df[col_cost] = pd.to_numeric(df[col_cost], errors='coerce')
df[col_rating] = pd.to_numeric(df[col_rating], errors='coerce')

df = df.dropna(subset=[col_cost, col_rating])

# === Prepare Features ===
X = df[[col_city, col_cuisine]]
y_cost = df[col_cost]
y_rating = df[col_rating]

encoder = OneHotEncoder(handle_unknown="ignore")
X_encoded = encoder.fit_transform(X)

# === Train Regressors ===
cost_model = RandomForestRegressor(n_estimators=200, random_state=42)
rating_model = RandomForestRegressor(n_estimators=200, random_state=42)

cost_model.fit(X_encoded, y_cost)
rating_model.fit(X_encoded, y_rating)

# === Save Models ===
os.makedirs("models", exist_ok=True)
joblib.dump(cost_model, "models/cost_model.joblib")
joblib.dump(rating_model, "models/rating_model.joblib")
joblib.dump(encoder, "models/ml_encoder.joblib")

print("✅ Models trained and saved in /models folder:")
print("- cost_model.joblib")
print("- rating_model.joblib")
print("- ml_encoder.joblib")
