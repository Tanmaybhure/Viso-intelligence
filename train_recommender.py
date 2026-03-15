# train_recommender.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import os

# ---------- CONFIG ----------
DATA_PATH = "data/zomato_data.xlsx"   # adjust if your file name differs
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# ---------- LOAD ----------
df = pd.read_excel(DATA_PATH)   # or pd.read_csv if csv
df.columns = [c.strip() for c in df.columns]

# Smart column names (adjust to your df)
def get_col_like(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        for cand in candidates:
            if cand.lower() in c.lower():
                return c
    return None

col_city = get_col_like(df, ["city","location"])
col_cuis = get_col_like(df, ["cuisines","cuisine"])
col_cost = get_col_like(df, ["average_cost_for_two","avg_cost_for_two","cost_for_two","average_cost"])
col_rating = get_col_like(df, ["aggregate_rating","rating"])
col_votes = get_col_like(df, ["votes","vote"])

# keep dataframe minimal
df = df[[col_city, col_cuis, col_cost, col_rating, col_votes]].copy()
df = df.rename(columns={col_city:"city", col_cuis:"cuisine", col_cost:"cost", col_rating:"rating", col_votes:"votes"})

# ---------- PREPROCESS ----------
# normalise types and clean
df['city'] = df['city'].astype(str).str.strip().str.lower()
df['cuisine'] = df['cuisine'].astype(str).fillna("").str.lower()

# explode multi-cuisines (take each cuisine separately)
df['cuisine'] = df['cuisine'].str.split(',')
df = df.explode('cuisine')
df['cuisine'] = df['cuisine'].str.strip()

# drop rows missing key numeric fields
df['cost'] = pd.to_numeric(df['cost'], errors='coerce')
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
df['votes'] = pd.to_numeric(df['votes'], errors='coerce').fillna(0)

df = df.dropna(subset=['rating', 'cost', 'cuisine', 'city'])

# optional: ignore very rare cuisine-city pairs
# keep = df.groupby(['city','cuisine']).size().reset_index(name='count')
# keep = keep[keep['count'] >= 3]  # threshold
# df = df.merge(keep[['city','cuisine']], on=['city','cuisine'], how='inner')

# ---------- FEATURES & ENCODING ----------
X_cat = df[['city', 'cuisine']].astype(str)
X_num = df[['cost','votes']].fillna(0).values
y = df['rating'].values

ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
X_cat_enc = ohe.fit_transform(X_cat)

X = np.hstack([X_num, X_cat_enc])

# ---------- TRAIN ----------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# ---------- EVAL ----------
pred = model.predict(X_test)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
print(f"MAE: {mae:.3f}  RMSE: {rmse:.3f}")

# ---------- SAVE ----------
joblib.dump(model, os.path.join(MODEL_DIR, "rf_model.joblib"))
joblib.dump(ohe, os.path.join(MODEL_DIR, "ohe_encoder.joblib"))
print("Saved model and encoder to", MODEL_DIR)
