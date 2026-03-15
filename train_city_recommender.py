import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# === Load your dataset ===
file_path = "data/zomato_data.xlsx"  # change if your file is somewhere else
df = pd.read_excel(file_path)

# === Auto-detect columns (handles variations like City, location, cuisines, etc.) ===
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

if not col_city or not col_cuisine:
    raise ValueError(f"❌ Could not detect 'city' or 'cuisine' column. Found columns: {list(df.columns)}")

print(f"✅ Detected columns — City: {col_city}, Cuisine: {col_cuisine}")

# === Clean data ===
df[col_city] = df[col_city].astype(str).str.strip()
df[col_cuisine] = df[col_cuisine].astype(str).str.split(",").str[0].str.strip()  # use first cuisine

# === Prepare data ===
X = df[[col_cuisine]]
y = df[col_city]

# === Encode cuisine ===
encoder = OneHotEncoder(handle_unknown="ignore")
X_encoded = encoder.fit_transform(X)

# === Train classifier ===
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_encoded, y)

# === Save models ===
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/city_recommender.joblib")
joblib.dump(encoder, "models/cuisine_encoder.joblib")

print("✅ Model trained successfully and saved to 'models' folder!")
