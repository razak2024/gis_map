"""GIS Well Integrity Monitoring (single-file app).

Install: pip install "streamlit>=1.50" streamlit-folium folium pandas numpy openpyxl scikit-learn
Run:     streamlit run well_integrity_gis.py
Data:    keep Well_Register_GIS.xlsx and annuli_data.xlsx in the same folder, or upload them in the app.
"""
from pathlib import Path
import io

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


# ---------- Pressure data and screening classification ----------
ANNULI = ["A", "B", "C", "D"]


def well_key(name):
    return "".join(str(name).upper().split())


def pressure_sheets(src):
    """Sheets that contain a 'Puits' column."""
    book = pd.read_excel(src, sheet_name=None, nrows=0)
    return [n for n, d in book.items() if "Puits" in [str(c).strip() for c in d.columns]]


def read_pressure(src, sheet):
    raw = pd.read_excel(src, sheet_name=sheet)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.dropna(subset=["Puits"])
    out = pd.DataFrame({"Well": raw["Puits"].astype(str).str.strip()})
    out["Reading date"] = pd.to_datetime(raw.get("Date de relevé des pressions"), errors="coerce", dayfirst=True)
    for label, col in [("WHP", "WHP (PSIG)")] + [(f"EA-{a}", f"EA-{a}(PSIG)") for a in ANNULI]:
        source = raw[col] if col in raw else pd.Series(index=raw.index, dtype=object)
        out[f"{label} (psig)"] = pd.to_numeric(source, errors="coerce")
        # Keep the original entry so codes such as ENS or V.B are not lost
        out[f"{label} entry"] = source.fillna("").astype(str).str.strip()
    out["Observations"] = raw.get("Observations", pd.Series("", index=raw.index)).fillna("").astype(str).str.strip()
    # Latest reading per well
    out["key"] = out["Well"].map(well_key)
    return out.sort_values("Reading date").drop_duplicates("key", keep="last").sort_values("Well")


def classify(data, low=100, high=1000):
    """Screening rule on annulus pressures. Not a MAASP assessment."""
    def rule(r):
        read_ = {a: r[f"EA-{a} (psig)"] for a in ANNULI if pd.notna(r[f"EA-{a} (psig)"])}
        worst = max(read_.values(), default=None)
        outer = max((v for a, v in read_.items() if a != "A"), default=0)
        if worst is None:
            return "Not assessed", "No numeric annulus reading"
        if worst >= high:
            return "Red", f"An annulus is at or above {high} psig"
        if outer >= low:
            return "Red", f"Outer annulus (B, C or D) at or above {low} psig"
        if worst >= low:
            return "Orange", f"Annulus A at or above {low} psig"
        if worst > 0:
            return "Yellow", f"Annulus pressure below {low} psig"
        if "A" not in read_:
            return "Not assessed", "Annulus A not read"
        return "Green", "All numeric annulus readings are zero"

    out = data.copy()
    out[["Pressure class", "Reason"]] = [rule(r) for _, r in out.iterrows()]
    out["Annuli read"] = [", ".join(a for a in ANNULI if pd.notna(r[f"EA-{a} (psig)"]))
                          for _, r in out.iterrows()]
    return out


def classification_excel(table, low, high):
    buf = io.BytesIO()
    rules = pd.DataFrame({"Rule (screening only, not a MAASP assessment)": [
        f"Red: any annulus >= {high} psig, or annulus B/C/D >= {low} psig",
        f"Orange: annulus A >= {low} psig",
        f"Yellow: annulus pressure above 0 and below {low} psig",
        "Green: annulus A read and all numeric annulus readings are zero",
        "Not assessed: none of the above. Text codes are not counted as readings.",
        "WHP is exported but not used for classification."]})
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        table.drop(columns="key").to_excel(xl, sheet_name="Classification", index=False)
        rules.to_excel(xl, sheet_name="Rules", index=False)
        for ws in xl.book:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = 18 if ws.title == "Classification" else 80
        xl.book["Classification"].auto_filter.ref = xl.book["Classification"].dimensions
        for cell in xl.book["Classification"]["B"][1:]:
            cell.number_format = "dd/mm/yyyy"
    return buf.getvalue()


# ---------- Register and map helpers ----------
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


def as_excel(frame):
    buf = io.BytesIO()
    frame.to_excel(buf, index=False)
    return buf.getvalue()


# ---------- Data ----------
with st.sidebar:
    with st.expander("Data files"):
        reg_up = st.file_uploader("Well register (.xlsx)", type="xlsx")
        p_up = st.file_uploader("Annuli pressures (.xlsx)", type="xlsx")
    reg_src = io.BytesIO(reg_up.getvalue()) if reg_up else DEFAULT
    p_default = DEFAULT.with_name("annuli_data.xlsx")
    p_bytes = p_up.getvalue() if p_up else (p_default.read_bytes() if p_default.exists() else None)
    if not reg_up and not DEFAULT.exists():
        st.info("Upload a well register to start.")
        st.stop()
    df = load(reg_src)
    df["Status source"] = np.where(df["Integrity"] == "Not assessed", "None", "Register")

    table = None
    low, high = 100, 1000
    if p_bytes:
        sheet = st.selectbox("Pressure sheet", pressure_sheets(io.BytesIO(p_bytes)))
        with st.expander("Classification thresholds"):
            low = st.number_input("Pressure threshold (psig)", 1, 5000, 100, 50)
            high = st.number_input("High threshold (psig)", int(low), 10000, max(1000, int(low)), 100)
        table = classify(read_pressure(io.BytesIO(p_bytes), sheet), low, high)
        table["In register"] = table["key"].isin(set(df["Well"].map(well_key)))
        classes = dict(zip(table["key"], table["Pressure class"]))
        found = df["Well"].map(lambda w: classes.get(well_key(w), "Not assessed"))
        use = (df["Integrity"] == "Not assessed") & (found != "Not assessed")
        df.loc[use, "Integrity"] = found[use]
        df.loc[use, "Status source"] = "Pressure screening"

    st.header("Filters")
    view = df
    search = st.text_input("Well name contains")
    if search:
        view = view[view["Well"].str.contains(search, case=False, regex=False)]
    for label in ["Field", "Well type", "Operation status", "Integrity", "Risk", "Compliance"]:
        chosen = st.multiselect(label, sorted(df[label].unique()), placeholder="All")
        if chosen:
            view = view[view[label].isin(chosen)]

    with st.expander("Critical cluster settings"):
        levels = st.multiselect("Critical means integrity", list(COLORS)[:4], default=["Red", "Orange"])
        radius = st.slider("Neighbour distance (km)", 0.5, 20.0, 3.0, 0.5)
        min_wells = st.slider("Minimum wells per cluster", 2, 10, 3)

# ---------- Header ----------
st.title("Well integrity GIS monitoring")
if table is not None and table["Reading date"].notna().any():
    first, last = table["Reading date"].min(), table["Reading date"].max()
    st.caption(f"Pressure readings from {first:%d/%m/%Y} to {last:%d/%m/%Y}, "
               f"{(pd.Timestamp.today() - last).days} days since the latest one.")

hot = clusters(view[view["Integrity"].isin(levels)], radius, min_wells)
mapped = view.dropna(subset=["Latitude", "Longitude"])
m = st.columns(5)
m[0].metric("Wells shown", len(view))
m[1].metric("Critical", int(view["Integrity"].isin(levels).sum()))
m[2].metric("Not assessed", int((view["Integrity"] == "Not assessed").sum()))
m[3].metric("Clusters", int(hot["Cluster"].nunique()))
m[4].metric("Non-compliant", int((view["Compliance"] == "Non-Compliant").sum()))

t_map, t_over, t_press, t_data = st.tabs(["Map", "Overview", "Pressure data", "Wells and data quality"])

# ---------- Map ----------
with t_map:
    fmap = folium.Map(location=[30.45, 6.6], zoom_start=9, tiles=None, control_scale=True)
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
        folium.CircleMarker([r.Latitude, r.Longitude], radius=7, color="#222", weight=1, fill=True,
                            fill_color=COLORS[r.Integrity], fill_opacity=0.95, tooltip=r.Well).add_to(wells)
    if len(mapped):
        fmap.fit_bounds([[mapped.Latitude.min(), mapped.Longitude.min()],
                         [mapped.Latitude.max(), mapped.Longitude.max()]])
    folium.LayerControl().add_to(fmap)
    Fullscreen().add_to(fmap)
    MeasureControl(primary_length_unit="kilometers").add_to(fmap)

    left, right = st.columns([3, 1])
    with left:
        event = st_folium(fmap, height=600, use_container_width=True,
                          returned_objects=["last_object_clicked_tooltip"])
        st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {k}" for k, c in COLORS.items()),
                    unsafe_allow_html=True)
    with right:
        row = view[view["Well"] == (event or {}).get("last_object_clicked_tooltip")]
        if row.empty:
            st.caption("Click a well marker to see its record and pressures.")
        else:
            rec = row.iloc[0]
            st.subheader(rec["Well"])
            for k, v in rec.drop("Well").items():
                st.markdown(f"**{k}:** {'-' if pd.isna(v) else v}")
            if table is not None:
                p = table[table["key"] == well_key(rec["Well"])]
                if not p.empty:
                    p = p.iloc[0]
                    st.markdown(f"**Why:** {p['Reason']}")
                    st.dataframe(pd.DataFrame(
                        {"Point": ["WHP", "EA-A", "EA-B", "EA-C", "EA-D"],
                         "Reading (psig or code)": [p[f"{n} entry"] or "-" for n in ["WHP", "EA-A", "EA-B", "EA-C", "EA-D"]]}),
                        hide_index=True, width="stretch")

# ---------- Overview ----------
with t_over:
    if view.empty:
        st.write("No well matches the filters.")
    else:
        st.subheader("Integrity status by field")
        cross = pd.crosstab(view["Field"], view["Integrity"])
        order = [c for c in COLORS if c in cross]
        st.bar_chart(cross[order], color=[COLORS[c] for c in order], horizontal=True, height=480)
    st.subheader("Clustered critical wells")
    if hot.empty:
        st.write("No cluster with these settings. Try a larger distance or fewer wells.")
    else:
        st.dataframe(hot.sort_values(["Cluster", "Well"])[
            ["Cluster", "Well", "Field", "Integrity", "Status source"]], hide_index=True, width="stretch")

# ---------- Pressure ----------
with t_press:
    if table is None:
        st.write("Load a pressure file under Data files in the sidebar.")
    else:
        only = st.toggle("Only wells matching the filters")
        out = table[table["key"].isin(set(view["Well"].map(well_key)))] if only else table
        st.dataframe(out.drop(columns="key"), hide_index=True, width="stretch")
        a, b, c = st.columns(3)
        a.download_button("Classification (Excel)", classification_excel(out, low, high),
                          "pressure_classification.xlsx")
        b.download_button("Classification (CSV)", out.drop(columns="key").to_csv(index=False).encode("utf-8-sig"),
                          "pressure_classification.csv", "text/csv")
        raw = pd.read_excel(io.BytesIO(p_bytes), sheet_name=sheet)
        name_col = next(x for x in raw.columns if str(x).strip() == "Puits")
        if only:
            raw = raw[raw[name_col].map(well_key).isin(set(out["key"]))]
        c.download_button("Raw pressure readings (Excel)", as_excel(raw), "pressure_readings.xlsx")

# ---------- Data ----------
with t_data:
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download filtered wells (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                       "filtered_wells.csv", "text/csv")
    st.subheader("Records to fix")
    issues = {
        "Missing coordinates": df[df[["Latitude", "Longitude"]].isna().any(axis=1)]["Well"],
        "Missing well type": df[df["Well type"] == "Unknown"]["Well"],
        "Missing operation status": df[df["Operation status"] == "Unknown"]["Well"],
    }
    if table is not None:
        issues["In pressure file but not in register"] = table[~table["In register"]]["Well"]
    for label, names in issues.items():
        with st.expander(f"{label}: {len(names)}"):
            st.write(", ".join(names) or "None")
