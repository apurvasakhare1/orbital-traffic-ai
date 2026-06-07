import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.title("Orbital Traffic Intelligence Platform")

with open("data/active_20260605.json", "r") as f:
    satellites = json.load(f)

df = pd.DataFrame(satellites)

st.metric("Total Active Satellites", len(df))

fig = px.histogram(
    df,
    x="INCLINATION",
    nbins=50,
    title="Satellite Inclination Distribution"
)

st.plotly_chart(fig, use_container_width=True)

bins = [0,10,20,30,40,50,60,70,80,90,100,110,120,180]

df["INC_BAND"] = pd.cut(df["INCLINATION"], bins)

congestion = (
    df["INC_BAND"]
    .value_counts()
    .sort_values(ascending=False)
)

st.subheader("Orbital Congestion Ranking")

st.dataframe(congestion.reset_index())