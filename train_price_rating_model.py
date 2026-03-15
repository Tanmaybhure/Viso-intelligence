# train_price_rating_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib
import os

# === Load dataset ===
df = pd.read_excel("data/zomato_data.xlsx")

# --- Identify columns dynamically ---
def get_col(possible):
    for p in possible:
        for c in df.columns:
            if p.lower() in c.lower():
                return c
    return None

col_city = get_col(["city", "location"])
col_cuisine = get_col(["cuisines", "cuisine"])
col_cost = get_col(["average_cost_for_two", "avg_cost_for_two", "cost_for_two"])
col_rating = get_col(["aggregate_rating", "rating"])

# --- Clean dataframe ---
df = df[[col_city, col_cuisine, col_cost, col_rating]].dropna()
df.columns = ["city", "cuisines", "average_cost_for_two", "rating"]

# Remove invalid or zero entries
df = df[df["average_cost_for_two"] > 0]
df = df[df["rating"] > 0]

# --- Aggregate by city & cuisine (to avoid noisy duplicates) ---
df = (
    df.groupby(["city", "cuisines"])
    .agg({"average_cost_for_two": "mean", "rating": "mean"})
    .reset_index()
)

# --- Encode city & cuisines ---
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded = encoder.fit_transform(df[["city", "cuisines"]])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(["city", "cuisines"]))

# --- Define X and y ---
X = encoded_df
y_cost = df["average_cost_for_two"]
y_rating = df["rating"]

# --- Split datasets ---
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cost, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_rating, test_size=0.2, random_state=42)

# --- Train models ---
cost_model = RandomForestRegressor(n_estimators=200, random_state=42)
rating_model = RandomForestRegressor(n_estimators=200, random_state=42)

cost_model.fit(X_train_c, y_train_c)
rating_model.fit(X_train_r, y_train_r)

# --- Evaluate ---
mae_cost = mean_absolute_error(y_test_c, cost_model.predict(X_test_c))
mae_rating = mean_absolute_error(y_test_r, rating_model.predict(X_test_r))

print(f"✅ MAE (Cost): {mae_cost:.2f}")
print(f"✅ MAE (Rating): {mae_rating:.3f}")

# --- Save all models ---
os.makedirs("models", exist_ok=True)
joblib.dump(cost_model, "models/new_cost_model.joblib")
joblib.dump(rating_model, "models/new_rating_model.joblib")
joblib.dump(encoder, "models/new_encoder.joblib")

print("🎯 Training complete! Models saved successfully in 'models/' folder.")
