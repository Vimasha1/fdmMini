
# app/app.py
import streamlit as st, pandas as pd, numpy as np, joblib
from streamlit_folium import st_folium
import folium
from utils import COLORS, health_tip

st.set_page_config(page_title="CleanAir Compass", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/AQI_and_LatLong.csv")

@st.cache_resource
def load_model():
    return joblib.load("app/aqi_model.joblib")

df = load_data()
model = load_model()

st.title("CleanAir Compass")
st.caption("Explore global air quality and predict AQI categories from pollutant levels.")

with st.sidebar:
    st.header("Filters")
    countries = sorted([c for c in df['Country'].dropna().unique()])
    sel_countries = st.multiselect("Country", countries)
    subset = df[df['Country'].isin(sel_countries)] if sel_countries else df

    st.divider()
    st.header("What-if Prediction")
    co = st.number_input("CO AQI Value", 0.0, 500.0, 20.0, 1.0)
    ozone = st.number_input("Ozone AQI Value", 0.0, 500.0, 30.0, 1.0)
    no2 = st.number_input("NO2 AQI Value", 0.0, 500.0, 25.0, 1.0)
    pm25 = st.number_input("PM2.5 AQI Value", 0.0, 500.0, 35.0, 1.0)
    lat = st.number_input("Latitude", -90.0, 90.0, float(subset['lat'].mean()))
    lng = st.number_input("Longitude", -180.0, 180.0, float(subset['lng'].mean()))
    do_predict = st.button("Predict AQI Category", use_container_width=True)

col1, col2 = st.columns([3,2], gap="large")

with col1:
    st.subheader("City-level AQI Map")
    m = folium.Map(location=[subset['lat'].mean(), subset['lng'].mean()], zoom_start=2)
    for _, r in subset.iterrows():
        color = COLORS.get(r['AQI Category'], "#34495E")
        folium.CircleMarker(
            location=[r['lat'], r['lng']],
            radius=4,
            color=color, fill=True, fill_opacity=0.85,
            popup=f"{r['City']} | {r['AQI Category']} (AQI {r['AQI Value']})"
        ).add_to(m)
    st_folium(m, width=900, height=540)

with col2:
    st.subheader("Data (filtered)")
    st.dataframe(
        subset[['Country','City','AQI Value','AQI Category','CO AQI Value','Ozone AQI Value','NO2 AQI Value','PM2.5 AQI Value']].head(500),
        use_container_width=True, height=540
    )

if do_predict:
    X = np.array([[co, ozone, no2, pm25, lat, lng]], dtype=float)
    pred = model.predict(X)[0]
    prob = float(model.predict_proba(X).max())
    st.success(f"**Predicted Category:** {pred}  |  **Confidence:** {prob:.1%}")
    st.info(health_tip(pred))
