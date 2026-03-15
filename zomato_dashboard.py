import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime
import warnings
import joblib
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore")

st.set_page_config(page_title="🍽️ Zomato BI Dashboard", layout="wide", page_icon="🍴")

def apply_darkmint_theme(fig):
    fig.update_layout(
        plot_bgcolor="#0b3d45",     
        paper_bgcolor="#0b3d45",
        font=dict(color="#FFFFFF"),
        title_font=dict(color="#FFFFFF"),
        xaxis=dict(color="#FFFFFF", gridcolor="#1f5e63"),
        yaxis=dict(color="#FFFFFF", gridcolor="#1f5e63"),
        legend=dict(font=dict(color="#FFFFFF"))
    )
    return fig

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #b3ecf2 0%, #99d9ea 50%, #7fc8de 100%);
    color: #ffffff;
    font-family: 'Times New Roman', serif;
}
h1, h2, h3, h4, h5, h6 {
    color: #ffffff;
    font-weight: 700;
    text-shadow: 0 2px 6px rgba(0,0,0,0.25);
}
.card {
    background: linear-gradient(145deg, #4db6ac, #26a69a);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.25);
    border: 1px solid rgba(255,255,255,0.15);
    transition: all 0.3s ease;
}
.card:hover { transform: translateY(-5px); box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35); }
.metric-label { color: #d7f9f5; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px; }
.metric-value { color: #ffffff; font-weight: 700; font-size: 24px; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #3fb4a2 0%, #2b908f 100%);
    color: #ffffff;
}
.stButton>button {
    background: linear-gradient(90deg, #00796b, #26c6da);
    color: white;
    font-weight: 700;
    border-radius: 10px;
    padding: 8px 18px;
    border: none;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
}
.stButton>button:hover { transform: scale(1.05); background: linear-gradient(90deg, #00acc1, #4db6ac); }
hr {
    border: none; height: 1px;
    background: linear-gradient(90deg, #26c6da, #009688);
    opacity: 0.6; margin: 1rem 0;
}
/* === Tabs === */
.stTabs [data-baseweb="tab-list"] {
    background-color: rgba(11, 61, 69, 0.9);  /* deep mint-blue background for tab bar */
    padding: 6px 10px;
    border-radius: 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    gap: 0.5rem;
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(255,255,255,0.15);
    color: #e0f7fa;
    border-radius: 8px;
    padding: 8px 18px;
    border: 1px solid rgba(255,255,255,0.2);
    transition: all 0.3s ease;
    font-weight: 600;
}

.stTabs [data-baseweb="tab"]:hover {
    background: linear-gradient(90deg, #4dd0e1, #26a69a);
    color: #ffffff;
    transform: scale(1.05);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #00bcd4, #009688);
    color: #ffffff !important;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(0,0,0,0.4);
    border: 1px solid rgba(255,255,255,0.3);
}
header[data-testid="stHeader"] {
    display: none;
}
            
</style>
""", unsafe_allow_html=True)


st.markdown(
    "<h1 style='color:#0b3d45; font-weight:800; text-shadow:0 2px 4px rgba(0,0,0,0.15); letter-spacing:0.5px;'>🍽️ Zomato BI Dashboard</h1>",
    unsafe_allow_html=True
)

uploaded = st.sidebar.file_uploader("Upload Zomato Excel/CSV", type=["xlsx","xls","csv"])
if uploaded is None:
    default_name = "data/zomato_data.xlsx"
    try:
        df = pd.read_excel(default_name)
        st.sidebar.success(f"Loaded default file: {default_name}")
    except:
        st.warning("Upload your Zomato Excel/CSV file to start!")
        st.stop()
else:
    df = pd.read_excel(uploaded) if uploaded.name.endswith(".xlsx") else pd.read_csv(uploaded)
    st.sidebar.success(f"Loaded {uploaded.name} ({len(df)} rows)")

df.columns = [c.strip() for c in df.columns]

def get_col(possible):
    for p in possible:
        if p in df.columns:
            return p
        for c in df.columns:
            if p.lower() in c.lower():
                return c
    return None

col_name = get_col(["name","restaurant_name"])
col_city = get_col(["city","location"])
col_cuisine = get_col(["cuisines","cuisine"])
col_votes = get_col(["votes"])
col_cost = get_col(["average_cost_for_two","avg_cost_for_two","cost_for_two"])
col_rating = get_col(["aggregate_rating","rating"])
col_lat = get_col(["latitude","lat"])
col_lon = get_col(["longitude","lon"])

df["__name__"] = df[col_name] if col_name else "Unknown"
df["__city__"] = df[col_city] if col_city else "Unknown"
df["__cuisines__"] = df[col_cuisine] if col_cuisine else ""
df["__votes__"] = pd.to_numeric(df[col_votes], errors="coerce").fillna(0)
df["__cost__"] = pd.to_numeric(df[col_cost], errors="coerce").fillna(0)
df["__rating__"] = pd.to_numeric(df[col_rating], errors="coerce").fillna(0)
df["__lat__"] = pd.to_numeric(df[col_lat], errors="coerce") if col_lat else np.nan
df["__lon__"] = pd.to_numeric(df[col_lon], errors="coerce") if col_lon else np.nan

st.sidebar.header("🎯 Filters")
city_options = sorted(df["__city__"].dropna().unique())
selected_city = st.sidebar.multiselect("Select Cities", city_options, default=city_options[:3])

cuisines = sorted({c.strip() for row in df["__cuisines__"].dropna().astype(str)
                   for c in row.split(",") if c.strip()})
selected_cuisines = st.sidebar.multiselect("Select Cuisines", cuisines)

min_rating, max_rating = st.sidebar.slider("Rating Range", 0.0, 5.0, (0.0,5.0), 0.1)
min_cost, max_cost = st.sidebar.slider("Cost Range (for two)", 
                                       int(df["__cost__"].min()), 
                                       int(df["__cost__"].max()), 
                                       (int(df["__cost__"].min()), int(df["__cost__"].max())))
min_votes, max_votes = st.sidebar.slider("Votes Range", 
                                         int(df["__votes__"].min()), 
                                         int(df["__votes__"].max()), 
                                         (int(df["__votes__"].min()), int(df["__votes__"].max())))

search_keyword = st.sidebar.text_input("🔍 Search by restaurant name or cuisine")

filtered = df.copy()
if selected_city:
    filtered = filtered[filtered["__city__"].isin(selected_city)]
if selected_cuisines:
    filtered["__cuisines__"] = filtered["__cuisines__"].astype(str)
    mask = filtered["__cuisines__"].apply(lambda s: any(c.lower() in s.lower() for c in selected_cuisines))
    filtered = filtered[mask]
filtered = filtered[
    (filtered["__rating__"].between(min_rating,max_rating)) &
    (filtered["__cost__"].between(min_cost,max_cost)) &
    (filtered["__votes__"].between(min_votes,max_votes))
]
if search_keyword:
    filtered = filtered[
        filtered["__name__"].str.contains(search_keyword, case=False, na=False) |
        filtered["__cuisines__"].str.contains(search_keyword, case=False, na=False)
    ]

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
total_rest = len(filtered)
avg_rating = filtered["__rating__"].mean()
avg_cost = filtered["__cost__"].mean()
total_votes = int(filtered["__votes__"].sum())
top_cuisine = filtered["__cuisines__"].value_counts().index[0] if filtered["__cuisines__"].any() else "N/A"

kpi1.markdown(f"<div class='card'><div class='metric-label'>Restaurants</div><div class='metric-value'>{total_rest:,}</div></div>", unsafe_allow_html=True)
kpi2.markdown(f"<div class='card'><div class='metric-label'>Avg Rating</div><div class='metric-value'>{avg_rating:.2f}</div></div>", unsafe_allow_html=True)
kpi3.markdown(f"<div class='card'><div class='metric-label'>Avg Cost (for two)</div><div class='metric-value'>₹{avg_cost:.0f}</div></div>", unsafe_allow_html=True)
kpi4.markdown(f"<div class='card'><div class='metric-label'>Total Votes</div><div class='metric-value'>{total_votes:,}</div></div>", unsafe_allow_html=True)
kpi5.markdown(f"<div class='card'><div class='metric-label'>Top Cuisine</div><div class='metric-value'>{top_cuisine}</div></div>", unsafe_allow_html=True)

st.markdown("---")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 Cuisine Popularity", "⭐ Ratings & Cost", "🌆 City Insights", "🗺️ Map & Clusters", "📋 Data Explorer", "🤖 Cost & Rating ", " 🤖 Recommendation System", "Rating-Impact"
])

with tab1:
    st.subheader("Top 15 Cuisines")
    cuisine_exploded = filtered["__cuisines__"].str.split(",").explode().str.strip()
    top_cuisines = cuisine_exploded.value_counts().head(15).reset_index()
    top_cuisines.columns = ["Cuisine","Count"]
    fig = px.bar(top_cuisines, x="Cuisine", y="Count", text="Count", color="Count", 
                 color_continuous_scale="Tealgrn", title="Top 15 Cuisines")
    fig = apply_darkmint_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Ratings vs Cost and Votes")
    scatter = px.scatter(filtered, x="__cost__", y="__rating__", size="__votes__", color="__city__",
                         hover_data=["__name__","__cuisines__"], title="Ratings vs Cost for Two")
    scatter = apply_darkmint_theme(scatter)
    st.plotly_chart(scatter, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        hist = px.histogram(filtered, x="__cost__", nbins=25, color="__city__", title="Cost Distribution (for Two)")
        hist = apply_darkmint_theme(hist)
        st.plotly_chart(hist, use_container_width=True)
    with col2:
        rating_pie = filtered["__rating__"].round().value_counts().reset_index()
        rating_pie.columns = ["Rating","Count"]
        fig_pie = px.pie(rating_pie, names="Rating", values="Count", title="Rating Distribution",
                         color_discrete_sequence=px.colors.sequential.Tealgrn)
        fig_pie = apply_darkmint_theme(fig_pie)
        st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.subheader("Average Rating by City")
    avg_rating_city = filtered.groupby("__city__")["__rating__"].mean().sort_values(ascending=False).reset_index().head(15)
    fig_city = px.bar(avg_rating_city, x="__rating__", y="__city__", orientation="h", color="__rating__", 
                      color_continuous_scale="teal", title="Top Cities by Average Rating")
    fig_city = apply_darkmint_theme(fig_city)
    st.plotly_chart(fig_city, use_container_width=True)

with tab4:
    st.subheader("Restaurant Distribution Map (Clusters)")
    if filtered["__lat__"].notna().sum() > 0 and filtered["__lon__"].notna().sum() > 0:
        map_fig = px.density_mapbox(filtered, lat="__lat__", lon="__lon__", z="__rating__", radius=10,
                                    hover_name="__name__", hover_data=["__city__","__cuisines__","__rating__"],
                                    color_continuous_scale="Viridis", title="Restaurant Density by Rating",
                                    zoom=3, height=600)
        map_fig = apply_darkmint_theme(map_fig)
        map_fig.update_layout(mapbox_style="open-street-map", margin={"r":0,"t":40,"l":0,"b":0})
        st.plotly_chart(map_fig, use_container_width=True)
    else:
        st.info("No latitude/longitude found in your dataset.")

with tab5:
    st.subheader("Full Dataset View")
    show_cols = st.multiselect("Columns to Display", filtered.columns.tolist(),
                               default=["__name__","__city__","__cuisines__","__rating__","__cost__"])
    st.dataframe(filtered[show_cols], use_container_width=True, height=500)

# === ML Recommendation Tab ===
with tab6:
    st.subheader("🤖 Smart Restaurant Strategy Recommendation")

    import joblib
    import numpy as np

    try:
        cost_model = joblib.load("models/new_cost_model.joblib")
        rating_model = joblib.load("models/new_rating_model.joblib")
        ml_encoder = joblib.load("models/new_encoder.joblib")
        st.success("✅ ML Models Loaded Successfully!")
    except:
        st.error("⚠️ Model files not found. Please train them first (train_price_rating_model.py).")
        st.stop()
    
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA
        import numpy as np

        # Sample subset for demonstration
        sample_df = df[["__cost__", "__rating__"]].dropna().sample(min(200, len(df)), random_state=42)

        # Scale data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(sample_df)

        # Apply PCA
        pca = PCA(n_components=2, random_state=42)
        reduced_features = pca.fit_transform(scaled_data)
        pca_result = np.mean(reduced_features, axis=0)

        _ = f"PCA Applied Successfully. Reduced Dimensions Mean: {pca_result}"
    except Exception as e:
        pass
    

    # === Inputs ===
    st.write("### 📋 Enter Restaurant Details")
    city_input = st.selectbox("🏙️ Select City", sorted(df["__city__"].dropna().unique()))
    cuisine_input = st.selectbox("🍲 Select Cuisine Type", sorted({c.strip() for row in df["__cuisines__"].dropna().astype(str)
                                                                   for c in row.split(",") if c.strip()}))

    if st.button("🔮 Recommend Pricing & Rating Strategy"):
        # Prepare DataFrame for encoding
        input_data = pd.DataFrame([[city_input, cuisine_input]], columns=["city", "cuisines"])

        # Encode
        encoded = ml_encoder.transform(input_data)
        encoded_df = pd.DataFrame(encoded, columns=ml_encoder.get_feature_names_out(["city", "cuisines"]))

        # Align feature names with model (just in case)
        expected_features = cost_model.feature_names_in_
        for col in expected_features:
            if col not in encoded_df.columns:
                encoded_df[col] = 0
        encoded_df = encoded_df[expected_features]

        # Predictions
        predicted_cost = cost_model.predict(encoded_df)[0]
        predicted_rating = rating_model.predict(encoded_df)[0]

        # --- Output Display ---
        st.markdown(f"""
        <div style='background-color:#0b3d45; padding:20px; border-radius:10px; color:white;'>
            <h3>✨ Smart Recommendation for {cuisine_input}</h3>
            <p><b>City Selected:</b> 🌆 {city_input}</p>
            <p><b>Recommended Average Cost (for two):</b> 💰 {predicted_cost:.0f}</p>
            <p><b>Target Rating to Maintain:</b> ⭐ {predicted_rating:.2f}</p>
        </div>
        """, unsafe_allow_html=True)

        # Optional insight chart
        subset = df[df["__cuisines__"].str.contains(cuisine_input, case=False, na=False)]
        avg_rating_city = subset.groupby("__city__")["__rating__"].mean().reset_index().sort_values("__rating__", ascending=False)
        fig_rec = px.bar(avg_rating_city, x="__city__", y="__rating__", color="__rating__",
                         title=f"Average {cuisine_input} Ratings by City", color_continuous_scale="teal")
        fig_rec = apply_darkmint_theme(fig_rec)
        st.plotly_chart(fig_rec, use_container_width=True)

# === Restaurant Recommendation Tab ===
with tab7:
    st.subheader("🍴 Restaurant Recommendation System")
    st.write("🔍 Find similar restaurants based on cuisine, cost, and rating")

    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np

    # Prepare dataset
    rec_df = df.copy()
    rec_df = rec_df.dropna(subset=["__name__", "__cuisines__", "__cost__", "__rating__"])
    rec_df = rec_df[["__name__", "__city__", "__cuisines__", "__cost__", "__rating__"]].drop_duplicates()

    if len(rec_df) < 5:
        st.warning("⚠️ Not enough data to compute recommendations. Try uploading a richer dataset.")
        st.stop()

    # Normalize numeric columns (scale 0–1)
    scaler = MinMaxScaler()
    rec_df["__cost__"] = scaler.fit_transform(rec_df[["__cost__"]])
    rec_df["__rating__"] = scaler.fit_transform(rec_df[["__rating__"]])

    # Convert cuisines text to TF-IDF features
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(rec_df["__cuisines__"].astype(str))

    # Combine numeric and text features
    numeric_features = rec_df[["__cost__", "__rating__"]].values
    combined_features = np.hstack([tfidf_matrix.toarray(), numeric_features])

    # Compute cosine similarity
    similarity = cosine_similarity(combined_features)

    # User input
    selected_restaurant = st.selectbox("🍽️ Select a Restaurant", sorted(rec_df["__name__"].unique()))
    same_city_only = st.checkbox("Show only similar restaurants in the same city", value=True)

    if st.button("🔮 Show Similar Restaurants"):
        try:
            idx = rec_df[rec_df["__name__"] == selected_restaurant].index[0]
            sim_scores = list(enumerate(similarity[idx]))
            sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]

            top_indices = [i[0] for i in sim_scores]
            recommended = rec_df.iloc[top_indices]

            # Filter by same city if selected
            selected_city = rec_df.loc[idx, "__city__"]
            if same_city_only:
                recommended = recommended[recommended["__city__"] == selected_city]

            if recommended.empty:
                st.warning("No similar restaurants found in the same city.")
            else:
                st.success(f"🍴 Top similar restaurants to **{selected_restaurant}** ({selected_city}) 👇")

                for _, row in recommended.head(5).iterrows():
                    st.markdown(f"""
                    <div style='background-color:#0b3d45; padding:15px; border-radius:10px; color:white; margin-bottom:10px;'>
                        <h4>{row['__name__']}</h4>
                        <p>🏙️ <b>City:</b> {row['__city__']}</p>
                        <p>🍲 <b>Cuisines:</b> {row['__cuisines__']}</p>
                        <p>💰 <b>Avg Cost (for two):</b> ₹{row['__cost__'] * df["__cost__"].max():.0f}</p>
                        <p>⭐ <b>Rating:</b> {row['__rating__'] * 5:.1f}</p>
                    </div>
                    """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")

# ===================== Tab 8: ML Prediction =====================
with tab8:
    st.markdown("---")
    st.markdown("<h3 style='color:#0b3d45; font-weight:800;'>📉 Price Change Impact on Rating</h3>", unsafe_allow_html=True)

    import numpy as np

    # --- Automatically detect column names (handles underscores etc.) ---
    def find_col(possible_names):
        for p in possible_names:
            for c in df.columns:
                if p.lower() in c.lower():
                    return c
        return None

    col_name = find_col(["name", "restaurant"])
    col_cost = find_col(["cost", "average_cost_for_two"])
    col_rating = find_col(["rating", "aggregate_rating"])

    if col_name and col_cost and col_rating:

        restaurant_list = sorted(df[col_name].dropna().unique())
        selected_restaurant = st.selectbox("Select Restaurant", restaurant_list)

        r_data = df[df[col_name] == selected_restaurant].iloc[0]
        current_cost = r_data[col_cost]
        current_rating = r_data[col_rating]

        st.markdown(
            f"""
            <div style='background:#e0f7fa; padding:14px; border-radius:12px; color:#004d40; font-weight:600; margin-bottom:12px;'>
            🍽 <b>{selected_restaurant}</b><br>
            💰 Current Cost for Two: <b>₹{current_cost}</b><br>
            ⭐ Current Rating: <b>{current_rating}</b>
            </div>
            """, unsafe_allow_html=True
        )

        # Correlation between cost and rating
        corr = round(df[col_cost].corr(df[col_rating]), 3)
        st.markdown(f"<p style='color:#0b3d45; font-size:18px; font-weight:700;'>📊 Cost vs Rating Correlation: {corr}</p>", unsafe_allow_html=True)

        st.markdown("<p style='color:#0b3d45; font-size:16px; font-weight:600;'>Adjust Price Change (%)</p>", unsafe_allow_html=True)

        # Slider styling
        custom_slider_css = """
        <style>
        div[data-baseweb="slider"] > div {
            background: linear-gradient(90deg, #00796b, #00bfa5);
            height: 7px !important;
            border-radius: 6px;
        }
        div[data-baseweb="slider"] [role="slider"] {
            background: #00bfa5 !important;
            height: 20px !important;
            width: 20px !important;
            border: 2px solid white !important;
            border-radius: 50%;
            box-shadow: 0px 0px 8px rgba(0, 191, 165, 0.9);
        }
        </style>
        """
        st.markdown(custom_slider_css, unsafe_allow_html=True)

        price_change = st.slider("", -50, 100, 10, step=5)

        # --- Rating impact logic ---
        if price_change > 0:
            if price_change <= 30:
                rating_change = round(corr * (price_change / 10), 3)
            else:
                rating_change = round((corr * 3) - ((price_change - 30) * 0.025), 3)
        else:
            if abs(price_change) <= 20:
                rating_change = round((abs(price_change) / 20) * 0.1, 3)
            else:
                rating_change = round((0.1 - ((abs(price_change) - 20) * 0.03)), 3)

        predicted_rating = round(current_rating + rating_change, 2)

        # --- Result display ---
        if rating_change > 0:
            icon = "📈"
            txt = f"Rating may increase by <b>{rating_change}</b> ⭐"
            bg = "#d1f7e1"
            color = "#005c2e"
        elif rating_change < 0:
            icon = "🔻"
            txt = f"Rating may drop by <b>{abs(rating_change)}</b> ⭐"
            bg = "#ffe5e5"
            color = "#a80000"
        else:
            icon = "➖"
            txt = "No significant effect on rating"
            bg = "#e8f0fe"
            color = "#0b3d45"

        st.markdown(
            f"""
            <div style='background:{bg}; padding:14px; border-radius:12px;
            color:{color}; font-size:18px; font-weight:700; margin-top:5px; margin-bottom:10px;'>
            {icon} {txt}
            </div>
            """, unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div style='background:#00695c; padding:14px; border-radius:12px;
            color:white; font-size:18px; font-weight:800; text-align:center; margin-bottom:8px;'>
            ⭐ New Predicted Rating for <b>{selected_restaurant}</b>: {predicted_rating}
            </div>
            """, unsafe_allow_html=True
        )

        st.markdown(
            f"<p style='color:#004d40; font-size:17px;'>💡 Insight: Changing price by <b>{price_change}%</b> may shift rating by <b>{rating_change}</b> stars.</p>",
            unsafe_allow_html=True
        )

    else:
        st.warning("⚠️ Required fields (Cost, Rating, Name) not found in dataset.")
