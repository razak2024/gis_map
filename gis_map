"""GIS Well Integrity Monitoring - run with: streamlit run app.py"""
from pathlib import Path
import folium
import numpy as np
import pandas as pd
import streamlit as st
from folium.plugins import Fullscreen, MeasureControl
from sklearn.cluster import DBSCAN
from streamlit_folium import st_folium

DEFAULT = Path(__file__).with_name("Well_Register_GIS.xlsx")
COLORS = {"Green": "#2e9e4f", "Yellow": "#f2c200", "Orange": "#ee7d11",
          "Red": "#d62828", "Not assessed": "#8a8f98"}
COLS = ["Well", "Field", "Drilling date", "Well type", "Operation status",
        "Longitude", "Latitude", "Depth (m)", "Remarks"]
ASSESS = {"Integrity": "Integrity Status", "Risk": "Risk Level", "Compliance": "Compliance Status"}


@st.cache_data
def load(src):
    raw = pd.read_excel(src, sheet_name="Well Register", header=None)
    titles = [str(v).strip() for v in raw.iloc[1]]
    body = raw.iloc[3:]
    df = body.iloc[:, 1:10].copy()
    df.columns = COLS
    for name, title in ASSESS.items():
        col = body.iloc[:, titles.index(title)] if title in titles else pd.Series(index=body.index, dtype=object)
        df[name] = col.fillna("Not assessed").astype(str).str.strip().str.title()
    df["Integrity"] = df["Integrity"].where(df["Integrity"].isin(COLORS), "Not assessed")
    df["Risk"] = df["Risk"].replace("Not Assessed", "Not assessed")
    df["Compliance"] = df["Compliance"].replace("Not Assessed", "Not assessed")
    df = df.dropna(subset=["Well"])
    for c in ["Longitude", "Latitude", "Depth (m)"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Drilling date"] = pd.to_datetime(df["Drilling date"], errors="coerce").dt.strftime("%d/%m/%Y")
    for c in ["Field", "Well type", "Operation status"]:
        df[c] = df[c].fillna("Unknown")
    return df.reset_index(drop=True)


def simulate(df):
    """Random values for demonstration only. Never written to Excel."""
    rng = np.random.default_rng(7)
    out = df.copy()
    out["Integrity"] = rng.choice(["Green", "Yellow", "Orange", "Red"], len(df), p=[.6, .2, .12, .08])
    out["Risk"] = out["Integrity"].map({"Green": "Low", "Yellow": "Medium", "Orange": "High", "Red": "Very High"})
    out["Compliance"] = np.where(out["Integrity"].isin(["Green", "Yellow"]), "Compliant", "Non-Compliant")
    return out


def clusters(crit, radius_km, min_wells):
    """DBSCAN on great-circle distance; returns critical wells that belong to a cluster."""
    crit = crit.dropna(subset=["Latitude", "Longitude"]).copy()
    if crit.empty:
        return crit.assign(Cluster=pd.Series(dtype=int))
    model = DBSCAN(eps=radius_km / 6371.0, min_samples=min_wells, metric="haversine")
    crit["Cluster"] = model.fit_predict(np.radians(crit[["Latitude", "Longitude"]])) + 1
    return crit[crit["Cluster"] > 0]


def haversine_km(lat, lon, lats, lons):
    lat, lon, lats, lons = map(np.radians, (lat, lon, lats, lons))
    a = np.sin((lats - lat) / 2) ** 2 + np.cos(lat) * np.cos(lats) * np.sin((lons - lon) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


st.set_page_config("Well Integrity GIS", "🛢️", layout="wide")
st.title("Well integrity GIS monitoring")

with st.sidebar:
    upload = st.file_uploader("Well register (.xlsx)", type="xlsx")
    if upload is None and not DEFAULT.exists():
        st.info("Upload a well register to start.")
        st.stop()
    df = load(upload or DEFAULT)
    demo = st.toggle("Demo mode (simulated assessments)")
    if demo:
        df = simulate(df)

    st.header("Filters")
    view = df
    for label in ["Field", "Well type", "Operation status", "Integrity", "Risk", "Compliance"]:
        chosen = st.multiselect(label, sorted(df[label].unique()), placeholder="All")
        if chosen:
            view = view[view[label].isin(chosen)]
    search = st.text_input("Well name contains")
    if search:
        view = view[view["Well"].str.contains(search, case=False, regex=False)]

    st.header("Critical clusters")
    levels = st.multiselect("Critical means integrity", list(COLORS)[:4], default=["Red", "Orange"])
    radius = st.slider("Neighbour distance (km)", 0.5, 20.0, 3.0, 0.5)
    min_wells = st.slider("Minimum wells per cluster", 2, 10, 3)

if demo:
    st.warning("Demo mode: integrity, risk and compliance values are random, not real well data.")
elif (view["Integrity"] == "Not assessed").all() and len(view):
    st.info("No integrity status yet. Fill columns K to M in the register, or switch on demo mode.")

hot = clusters(view[view["Integrity"].isin(levels)], radius, min_wells)
mapped = view.dropna(subset=["Latitude", "Longitude"])

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Wells shown", len(view))
m2.metric("Critical", int(view["Integrity"].isin(levels).sum()))
m3.metric("Non-compliant", int((view["Compliance"] == "Non-Compliant").sum()))
m4.metric("Clusters", int(hot["Cluster"].nunique()))
m5.metric("Without coordinates", len(view) - len(mapped))

fmap = folium.Map(tiles=None, control_scale=True)
folium.TileLayer("OpenStreetMap", name="Street map").add_to(fmap)
folium.TileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri World Imagery", name="Satellite", show=False).add_to(fmap)

zones = folium.FeatureGroup("Critical clusters").add_to(fmap)
for cid, g in hot.groupby("Cluster"):
    lat, lon = g["Latitude"].mean(), g["Longitude"].mean()
    reach = haversine_km(lat, lon, g["Latitude"], g["Longitude"]).max() + 0.3
    folium.Circle([lat, lon], radius=float(reach) * 1000, color="#d62828", fill=True,
                  fill_opacity=0.12, tooltip=f"Cluster {cid}: {len(g)} critical wells").add_to(zones)

wells = folium.FeatureGroup("Wells").add_to(fmap)
for r in mapped.itertuples():
    folium.CircleMarker([r.Latitude, r.Longitude], radius=7, color="#222", weight=1,
                        fill=True, fill_color=COLORS[r.Integrity], fill_opacity=0.95,
                        tooltip=r.Well).add_to(wells)

if len(mapped):
    fmap.fit_bounds([[mapped.Latitude.min(), mapped.Longitude.min()],
                     [mapped.Latitude.max(), mapped.Longitude.max()]])
folium.LayerControl().add_to(fmap)
Fullscreen().add_to(fmap)
MeasureControl(primary_length_unit="kilometers").add_to(fmap)

left, right = st.columns([3, 1])
with left:
    event = st_folium(fmap, height=620, use_container_width=True,
                      returned_objects=["last_object_clicked_tooltip"])
    st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {k}" for k, c in COLORS.items()),
                unsafe_allow_html=True)
with right:
    st.subheader("Well information")
    clicked = (event or {}).get("last_object_clicked_tooltip")
    row = view[view["Well"] == clicked]
    if row.empty:
        st.caption("Click a well marker to see its record.")
    else:
        for key, value in row.iloc[0].items():
            st.markdown(f"**{key}:** {'-' if pd.isna(value) else value}")

tab1, tab2 = st.tabs(["Clustered critical wells", "Filtered wells"])
with tab1:
    if hot.empty:
        st.write("No cluster with these settings. Try a larger distance or fewer wells.")
    else:
        st.dataframe(hot.sort_values(["Cluster", "Well"])[
            ["Cluster", "Well", "Field", "Integrity", "Risk", "Compliance"]],
            hide_index=True, width="stretch")
with tab2:
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download filtered wells (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                       "filtered_wells.csv", "text/csv")
