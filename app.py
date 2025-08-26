import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster, FastMarkerCluster
from streamlit_folium import st_folium
import os
import re

# =========================
# 🔧 EDIT THESE PATHS
# =========================
PATH_URL_CSV   = "Gerzenys_data.csv"  # URL Data (Green)
PATH_STORE_CSV = "Gerzeny_store.csv"                          # Store Data (Blue)

# ---------------- Page config & style ----------------
st.set_page_config(page_title="Gerzeny's Data — URL (Green) & Store (Blue)", page_icon="🌍", layout="wide")
st.markdown("""
<style>
.main-header{font-size:2.0rem;color:#1f77b4;text-align:center;margin:.25rem 0 .75rem;}
.cluster-popup{font-family:Arial, sans-serif;font-size:12px;line-height:1.25;padding:5px;max-width:320px;}
.block-container{padding-top: 0.8rem;}
.path-note{font-size:12px;color:#666;}
</style>
""", unsafe_allow_html=True)

# ---------------- Helpers ----------------
LAT_CANDIDATES = ["lat", "latitude", "lat_dd", "y", "lat_deg", "lat_value"]
LON_CANDIDATES = ["lon", "long", "longitude", "lng", "x", "long_dd", "lon_deg", "lon_value"]

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [re.sub(r"\s+", " ", str(c)).strip().lower() for c in df.columns]
    return df

def pick_first_existing(df: pd.DataFrame, candidates) -> str | None:
    for cand in candidates:
        if cand in df.columns:
            return cand
    return None

@st.cache_data(show_spinner=False)
def parse_csv(path_or_buf):
    """Returns (valid_df, valid_count, invalid_count, city_col, state_col, lat_col, lon_col)."""
    df_raw = pd.read_csv(path_or_buf)
    df = normalize_columns(df_raw)

    lat_col = pick_first_existing(df, LAT_CANDIDATES)
    lon_col = pick_first_existing(df, LON_CANDIDATES)

    if lat_col is None or lon_col is None:
        nums = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(nums) >= 2:
            lat_col, lon_col = nums[:2]
        else:
            return pd.DataFrame(), 0, len(df), None, None, None, None

    tmp = df.copy()
    tmp["__lat"] = pd.to_numeric(tmp[lat_col], errors="coerce")
    tmp["__lon"] = pd.to_numeric(tmp[lon_col], errors="coerce")
    mask = (
        tmp["__lat"].notna() & tmp["__lon"].notna()
        & tmp["__lat"].between(-90, 90) & tmp["__lon"].between(-180, 180)
    )
    valid = tmp.loc[mask].copy()
    valid.rename(columns={"__lat":"latitude","__lon":"longitude"}, inplace=True)
    valid.drop(columns=["__lat","__lon"], inplace=True, errors="ignore")

    city_col  = "city"  if "city"  in df.columns else None
    state_col = "state" if "state" in df.columns else None

    return valid, int(mask.sum()), int(len(df) - mask.sum()), city_col, state_col, lat_col, lon_col

def popup_html(row, city_col=None, state_col=None):
    parts = ["<div class='cluster-popup'>", "<b>📍 Location Details</b><br>"]
    if city_col and pd.notna(row.get(city_col)):   parts.append(f"<b>City:</b> {row[city_col]}<br>")
    if state_col and pd.notna(row.get(state_col)): parts.append(f"<b>State:</b> {row[state_col]}<br>")
    parts.append(f"<b>Latitude:</b> {row['latitude']:.6f}<br>")
    parts.append(f"<b>Longitude:</b> {row['longitude']:.6f}<br>")
    parts.append("</div>")
    return "".join(parts)

def tooltip_html(row, city_col=None, state_col=None):
    lines = []
    if city_col and pd.notna(row.get(city_col)):   lines.append(f"City: {row[city_col]}")
    if state_col and pd.notna(row.get(state_col)): lines.append(f"State: {row[state_col]}")
    lat_val = row.get("latitude", None); lon_val = row.get("longitude", None)
    if lat_val is not None and lon_val is not None:
        lines.append(f"Latitude: {float(lat_val):.6f}")
        lines.append(f"Longitude: {float(lon_val):.6f}")
    return "<br>".join(lines)

def add_layer(df, color, layer_name, cluster=True, fast=False, city_col=None, state_col=None):
    layer = folium.FeatureGroup(name=layer_name, overlay=True, control=True)
    if df.empty:
        return layer

    if cluster and fast:
        pts = df[["latitude","longitude"]].to_numpy().tolist()
        FastMarkerCluster(pts, name=f"{layer_name} Fast").add_to(layer)
        return layer

    cl = MarkerCluster(
        name=f"{layer_name} Clusters", overlay=True, control=False,
        options={'maxClusterRadius':50,'spiderfyOnMaxZoom':True,'showCoverageOnHover':True,'zoomToBoundsOnClick':True}
    )
    layer.add_child(cl)
    for _, r in df.iterrows():
        folium.Marker(
            [r["latitude"], r["longitude"]],
            tooltip=folium.Tooltip(tooltip_html(r, city_col, state_col), sticky=True, direction="top"),
            popup=folium.Popup(popup_html(r, city_col, state_col), max_width=320),
            icon=folium.Icon(color=color, icon="home", prefix="fa")
        ).add_to(cl)
    return layer

def build_map(url_df, store_df, cluster=True, fast_csv=False,
              city1=None, state1=None, city2=None, state2=None):
    if url_df.empty and store_df.empty:
        return folium.Map(location=[20,0], zoom_start=2)
    base = pd.concat(
        [url_df[["latitude","longitude"]]] if not url_df.empty else [] +
        [store_df[["latitude","longitude"]]] if not store_df.empty else [],
        ignore_index=True
    )
    m = folium.Map(location=[base["latitude"].mean(), base["longitude"].mean()], zoom_start=9)

    add_layer(url_df,   "green", "URL Data (Green)",  cluster, fast_csv, city1, state1).add_to(m)
    add_layer(store_df, "blue",  "Store Data (Blue)", cluster, fast_csv, city2, state2).add_to(m)

    folium.plugins.Fullscreen(position='topright').add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m

# --- column hiding for URL-data preview ---
HIDE_URL_COLS_NORMALIZED = {
    "id", "ip", "matchback", "device", "os", "browser", "user agent", "user_agent", "useragent"
}
def sanitize_url_preview(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    keep_cols = []
    for c in df.columns:
        c_norm = re.sub(r"\s+", " ", str(c)).strip().lower()
        if c_norm not in HIDE_URL_COLS_NORMALIZED:
            keep_cols.append(c)
    return df[keep_cols].copy()

# ---------------- App ----------------
def main():
    st.markdown('<h1 class="main-header">🌍 Gerzeny\'s Data — URL (Green) & Store (Blue)</h1>', unsafe_allow_html=True)

    st.markdown(
        f"<div class='path-note'>"
        f"<b>URL Data path:</b> {PATH_URL_CSV}<br>"
        f"<b>Store Data path:</b> {PATH_STORE_CSV}"
        f"</div>", unsafe_allow_html=True
    )

    with st.sidebar:
        st.header("⚙️ Map Settings")
        cluster = st.checkbox("Cluster locations", value=True)
        fast_csv = st.checkbox(
            "High-speed for large CSVs (FastMarkerCluster)",
            value=False,
            help="Faster for big files. Disables per-point tooltips/popups (Leaflet limitation)."
        )
        if fast_csv:
            st.warning("High-speed mode is ON: per-point tooltips & popups are disabled during cluster spiderfy.")

    # Load CSVs directly from paths
    url_df  = pd.DataFrame()
    store_df = pd.DataFrame()
    url_ok = url_bad = st_ok = st_bad = 0
    city1 = state1 = city2 = state2 = None

    if PATH_URL_CSV and os.path.exists(PATH_URL_CSV):
        url_df, url_ok, url_bad, city1, state1, _, _ = parse_csv(PATH_URL_CSV)
    else:
        st.warning(f"URL Data file not found at: {PATH_URL_CSV}")

    if PATH_STORE_CSV and os.path.exists(PATH_STORE_CSV):
        store_df, st_ok, st_bad, city2, state2, _, _ = parse_csv(PATH_STORE_CSV)
    else:
        st.warning(f"Store Data file not found at: {PATH_STORE_CSV}")

    # Metrics
    total = len(url_df) + len(store_df)
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Total Locations", f"{total:,}")
    with c2:
        if total:
            lat_all = pd.concat([s for s in [url_df.get("latitude"), store_df.get("latitude")] if s is not None], ignore_index=True)
            st.metric("Avg Latitude", f"{lat_all.mean():.6f}")
        else: st.metric("Avg Latitude", "—")
    with c3:
        if total:
            lon_all = pd.concat([s for s in [url_df.get("longitude"), store_df.get("longitude")] if s is not None], ignore_index=True)
            st.metric("Avg Longitude", f"{lon_all.mean():.6f}")
        else: st.metric("Avg Longitude", "—")

    # Map
    st.markdown("### 📍 Map (Green = URL Data, Blue = Store Data)")
    with st.spinner("Rendering map..."):
        fmap = build_map(
            url_df, store_df, cluster=cluster, fast_csv=fast_csv,
            city1=city1, state1=state1, city2=city2, state2=state2
        )
    st_folium(fmap, width=None, height=640, returned_objects=[])

    # ---- City bar chart (URL only) ----
    st.markdown("### 🧭 City Summary (URL Data)")
    if city1 and (city1 in url_df.columns):
        url_counts = url_df[city1].dropna().astype(str).value_counts().head(20)
        if not url_counts.empty:
            st.bar_chart(url_counts)
        else:
            st.info("No city values found in URL Data.")
    else:
        st.info("No 'city' column detected in URL Data.")

    # Data previews
    with st.expander("📊 URL Data (valid rows — sensitive columns hidden)"):
        if not url_df.empty:
            st.write(f"✅ Valid: {url_ok:,} | ❌ Invalid: {url_bad:,}")
            st.dataframe(sanitize_url_preview(url_df).head(50), use_container_width=True)
        else:
            st.info("No valid rows in URL Data.")

    with st.expander("📊 Store Data (valid rows)"):
        if not store_df.empty:
            st.write(f"✅ Valid: {st_ok:,} | ❌ Invalid: {st_bad:,}")
            st.dataframe(store_df.head(50), use_container_width=True)
        else:
            st.info("No valid rows in Store Data.")

if __name__ == "__main__":
    main()
