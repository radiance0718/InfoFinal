import json
import os
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

# ==========================================
# Page Configuration & Styling
# ==========================================
st.set_page_config(
    page_title="UrbanHeatLens | NYC Urban Heat Drivers Visual Analytics",
    layout="wide",
    initial_sidebar_state="collapsed",
)

alt.data_transformers.disable_max_rows()

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 1.2rem;
    }
    .diag-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-left: 4px solid #facc15;
        border-radius: 8px;
        padding: 10px 14px;
        color: #f8fafc;
        font-size: 0.9rem;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_DIR = "./data_cleaned"

BOROUGH_COLORS = {
    "Manhattan": "#f59e0b",
    "Brooklyn": "#3b82f6",
    "Queens": "#10b981",
    "Bronx": "#ef4444",
    "Staten Island": "#8b5cf6",
}

COASTAL_COLORS = {
    "Coastal": "#06b6d4",
    "Inland": "#f97316",
}

# Regular Hexagon SVG Path for Orthogonal Vegetative Cover Overlay
HEX_SVG_PATH = "M0,-1 L0.866,-0.5 L0.866,0.5 L0,1 L-0.866,0.5 L-0.866,-0.5 Z"


def _simplify_ring(ring: list, tol: float = 0.00045, decimals: int = 4) -> list:
    """
    Lightweight vertex thinning + coordinate rounding (4 decimals ~ 11m precision)
    to shrink GeoJSON payload by ~8-10x without visible distortion at city scale.
    """
    if not ring or len(ring) <= 4:
        return [[round(pt[0], decimals), round(pt[1], decimals)] for pt in ring]

    out = [[round(ring[0][0], decimals), round(ring[0][1], decimals)]]
    last_x, last_y = out[0]
    for pt in ring[1:-1]:
        x, y = round(pt[0], decimals), round(pt[1], decimals)
        if abs(x - last_x) >= tol or abs(y - last_y) >= tol:
            out.append([x, y])
            last_x, last_y = x, y
    end_pt = [round(ring[-1][0], decimals), round(ring[-1][1], decimals)]
    if end_pt != out[-1]:
        out.append(end_pt)
    if len(out) < 4:
        return [[round(pt[0], decimals), round(pt[1], decimals)] for pt in ring]
    return out


def _simplify_geojson(geojson_data: dict, tol: float = 0.00045, decimals: int = 4) -> dict:
    simplified_features = []
    for feat in geojson_data.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            new_coords = [_simplify_ring(r, tol, decimals) for r in coords]
        elif gtype == "MultiPolygon":
            new_coords = [[_simplify_ring(r, tol, decimals) for r in poly] for poly in coords]
        else:
            new_coords = coords
        simplified_features.append(
            {
                "type": "Feature",
                "properties": feat.get("properties", {}),
                "geometry": {"type": gtype, "coordinates": new_coords},
            }
        )
    return {"type": "FeatureCollection", "features": simplified_features}


# ==========================================
# Data Loading & Caching
# ==========================================
@st.cache_data(show_spinner="Loading UrbanHeatLens multi-source datasets...")
def load_data():
    master_path = os.path.join(DATA_DIR, "nyc_zcta_master.csv")
    geojson_path = os.path.join(DATA_DIR, "nyc_modzcta_boundaries.geojson")

    df_master = pd.read_csv(master_path, dtype={"zcta": str, "modzcta": str})
    df_master["zcta"] = df_master["zcta"].str.zfill(5)
    df_master["modzcta"] = df_master["modzcta"].fillna(df_master["zcta"]).astype(str).str.zfill(5)
    df_master["borough"] = df_master["borough"].fillna("Unknown")
    df_master["neighborhood_name"] = df_master["neighborhood_name"].fillna(
        df_master.get("uhf_name", pd.Series("NYC Neighborhood", index=df_master.index))
    )

    if "is_coastal" not in df_master.columns:
        df_master["is_coastal"] = True
    df_master["coastal_group"] = np.where(df_master["is_coastal"], "Coastal", "Inland")

    df_master = df_master[
        df_master["borough"].isin(BOROUGH_COLORS.keys()) & df_master["surface_temp_f"].notna()
    ].copy()

    with open(geojson_path, "r", encoding="utf-8") as f:
        geojson_data = _simplify_geojson(json.load(f))

    return df_master, geojson_data


def build_geojson_features(geojson_data: dict, df_sub: pd.DataFrame, focal_zcta: str):
    by_code = {}
    for _, r in df_sub.iterrows():
        d = r.to_dict()
        by_code[str(r["modzcta"]).zfill(5)] = d
        by_code[str(r["zcta"]).zfill(5)] = d

    features = []
    for feat in geojson_data.get("features", []):
        props = feat.get("properties", {}).copy()
        mod_id = str(props.get("modzcta", "")).strip().zfill(5)
        if mod_id == "99999":
            continue
        match = by_code.get(mod_id)
        if match is None:
            for z in str(props.get("zcta", "")).split(","):
                zc = z.strip().zfill(5)
                if zc in by_code:
                    match = by_code[zc]
                    break
        if match is not None:
            zcode = str(match["zcta"]).zfill(5)
            props.update(
                {
                    "zcta_code": zcode,
                    "neighborhood_name": str(match.get("neighborhood_name", "")),
                    "borough": str(match.get("borough", "")),
                    "coastal_group": str(match.get("coastal_group", "")),
                    "surface_temp_f": round(float(match["surface_temp_f"]), 2)
                    if pd.notna(match.get("surface_temp_f"))
                    else None,
                    "vegetative_cover_pct": round(float(match["vegetative_cover_pct"]), 1)
                    if pd.notna(match.get("vegetative_cover_pct"))
                    else None,
                    "bldg_coverage_ratio": round(float(match["bldg_coverage_ratio"]), 2)
                    if pd.notna(match.get("bldg_coverage_ratio"))
                    else None,
                    "poverty_pct": round(float(match["poverty_pct"]), 1)
                    if pd.notna(match.get("poverty_pct"))
                    else None,
                    "median_income_usd": round(float(match["median_income_usd"]), 0)
                    if pd.notna(match.get("median_income_usd"))
                    else None,
                    "is_focal": (zcode == focal_zcta),
                }
            )
            features.append({"type": "Feature", "geometry": feat["geometry"], "properties": props})
    return features


def build_park_background_features(geojson_data: dict, active_features: list):
    """
    Extract sub-polygons from MODZCTA 99999 (non-residential parks & open spaces such as
    Central Park, Prospect Park, Flushing Meadows, etc.) that fall within the bounding box
    of the currently filtered residential ZCTAs, so maps have no missing holes while preserving zoom.
    """
    if not active_features:
        return []

    lons, lats = [], []

    def _collect_bbox(coords):
        if not coords:
            return
        if isinstance(coords[0], (int, float)) and len(coords) >= 2:
            lons.append(coords[0])
            lats.append(coords[1])
        else:
            for c in coords:
                _collect_bbox(c)

    for f in active_features:
        _collect_bbox(f.get("geometry", {}).get("coordinates", []))

    if not lons or not lats:
        return []

    min_lon, max_lon = min(lons) - 0.005, max(lons) + 0.005
    min_lat, max_lat = min(lats) - 0.005, max(lats) + 0.005

    park_features = []
    for feat in geojson_data.get("features", []):
        mod_id = str(feat.get("properties", {}).get("modzcta", "")).strip().zfill(5)
        if mod_id != "99999":
            continue
        geom = feat.get("geometry", {})
        gtype = geom.get("type", "")
        raw_polys = geom.get("coordinates", []) if gtype == "MultiPolygon" else ([geom.get("coordinates", [])] if gtype == "Polygon" else [])
        for poly_coords in raw_polys:
            if not poly_coords or not poly_coords[0]:
                continue
            ring = poly_coords[0]
            p_lons = [pt[0] for pt in ring if len(pt) >= 2]
            p_lats = [pt[1] for pt in ring if len(pt) >= 2]
            if not p_lons or not p_lats:
                continue
            cx, cy = sum(p_lons) / len(p_lons), sum(p_lats) / len(p_lats)
            if min_lon <= cx <= max_lon and min_lat <= cy <= max_lat:
                park_features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": poly_coords},
                        "properties": {
                            "label": "Non-Residential / Park & Open Space (MODZCTA 99999)",
                            "note": "Excluded from residential ZCTA census metrics (e.g., Central Park, Prospect Park)",
                        },
                    }
                )
    return park_features


# ==========================================
# Initialize Data & Global Coordinated Control Bar
# ==========================================
df_master, geojson_data = load_data()

CORE_FACTORS = {
    "Surface Temp (°F)": ("surface_temp_f", "Daytime Summer Land Surface Temperature (°F)"),
    "Vegetative Cover (%)": ("vegetative_cover_pct", "Total Vegetative Cover (Parks, Yards & Trees, %)"),
    "Building Coverage (FAR)": ("bldg_coverage_ratio", "Building Coverage Ratio (Bldg/Lot FAR)"),
    "Poverty Rate (%)": ("poverty_pct", "U.S. Census ACS Poverty Rate (%)"),
    "Median Income ($)": ("median_income_usd", "U.S. Census ACS Median Household Income (USD)"),
}

all_boroughs = sorted(list(BOROUGH_COLORS.keys()))
all_coastal_groups = ["Coastal", "Inland"]


def reset_all_selections():
    st.session_state["borough_filter"] = all_boroughs
    st.session_state["coastal_filter"] = all_coastal_groups
    st.session_state["brush_axis_filter"] = "Surface Temp (°F)"
    st.session_state["focal_zcta"] = "None"
    for factor_label in CORE_FACTORS:
        st.session_state.pop(f"brush_slider_{factor_label}", None)


hdr_left, hdr_right = st.columns([5.6, 1.0], vertical_alignment="center")
with hdr_left:
    st.markdown("## UrbanHeatLens: Environmental & Socioeconomic Drivers of Urban Heat in NYC")
with hdr_right:
    st.button(
        "Clear Select",
        on_click=reset_all_selections,
        type="secondary",
        width="stretch",
        help="Reset all borough, coastal/inland, focal ZCTA, and axis brush selections to default.",
    )

st.caption(
    "Coordinated Three-View Visual Analytics integrating **Satellite Land Surface Temperature (LST)**, "
    "**LiDAR Total Vegetative Cover % (Parks, Yards & Street Trees)**, **NYC MapPLUTO (Building Coverage)**, "
    "and **U.S. Census ACS (Poverty Rate & Median Household Income)** — with **Coastal vs. Inland Stratification**."
)

ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4, ctrl_c5 = st.columns([1.2, 1.0, 1.25, 1.0, 1.15], gap="small")

with ctrl_c1:
    selected_boroughs = st.multiselect(
        "1. Filter by Borough",
        options=all_boroughs,
        default=all_boroughs,
        key="borough_filter",
    )
    if not selected_boroughs:
        selected_boroughs = all_boroughs

with ctrl_c2:
    selected_coastal = st.multiselect(
        "2. Coastal / Inland Regime",
        options=all_coastal_groups,
        default=all_coastal_groups,
        key="coastal_filter",
    )
    if not selected_coastal:
        selected_coastal = all_coastal_groups

with ctrl_c4:
    brush_axis_label = st.selectbox(
        "4. View 2 Axis Brushing Factor",
        options=list(CORE_FACTORS.keys()),
        index=0,
        key="brush_axis_filter",
    )
    brush_col = CORE_FACTORS[brush_axis_label][0]

with ctrl_c5:
    col_min = float(np.floor(df_master[brush_col].min() * 10) / 10.0)
    col_max = float(np.ceil(df_master[brush_col].max() * 10) / 10.0)
    step_val = 1000.0 if brush_col == "median_income_usd" else 0.2
    brush_range = st.slider(
        f"Brush Range: {brush_axis_label}",
        min_value=col_min,
        max_value=col_max,
        value=(col_min, col_max),
        step=step_val,
        key=f"brush_slider_{brush_axis_label}",
    )

# Apply Borough + Coastal/Inland + View 2 Axis Brushing Filters
df_filtered = df_master[
    (df_master["borough"].isin(selected_boroughs))
    & (df_master["coastal_group"].isin(selected_coastal))
    & (df_master[brush_col].between(brush_range[0], brush_range[1]))
].copy()

if df_filtered.empty:
    st.warning("No ZCTAs match the current filter criteria. Resetting to all ZCTAs in selected boroughs.")
    df_filtered = df_master[df_master["borough"].isin(selected_boroughs)].copy()

with ctrl_c3:
    if "focal_zcta" not in st.session_state:
        st.session_state["focal_zcta"] = "None"
    zcta_opts = ["None"] + df_filtered["zcta"].sort_values().tolist()
    zcta_fmt = {"None": "None"}
    for _, r in df_filtered.iterrows():
        zcta_fmt[r["zcta"]] = f"{r['zcta']} — {r['neighborhood_name']} ({r['coastal_group']})"
    def_idx = zcta_opts.index(st.session_state["focal_zcta"]) if st.session_state["focal_zcta"] in zcta_opts else 0
    focal_zcta = st.selectbox(
        "3. Focal ZCTA (Coordinated Highlight)",
        options=zcta_opts,
        index=def_idx,
        format_func=lambda z: zcta_fmt.get(z, z),
    )
    st.session_state["focal_zcta"] = focal_zcta

st.markdown("---")

# ==========================================
# TOP ROW: View 1 (Dual-Channel Spatial Map) & View 3 (Factor-Switching Stratified Regression Plot)
# ==========================================
col_v1, col_v3 = st.columns([1.15, 1.08], gap="large")

with col_v1:
    st.markdown("#### View 1: Dual-Channel Spatial Map (Surface Temp Base × Orthogonal Overlay)")
    st.caption("Base choropleth encodes **Daytime Summer Surface Temperature (°F)**; toggle orthogonal geometric overlays:")

    OV_VEG = "Vegetative Cover (%)"
    OV_RING = "Socioeconomic Rings (Poverty %)"
    OV_BLDG = "Building Coverage (FAR)"
    OV_NONE = "None (Temperature Base Only)"

    overlay_mode = st.segmented_control(
        "Toggle Orthogonal Geometric Overlay",
        options=[OV_VEG, OV_RING, OV_BLDG, OV_NONE],
        default=OV_VEG,
        label_visibility="collapsed",
    )
    if not overlay_mode:
        overlay_mode = OV_VEG

    features = build_geojson_features(geojson_data, df_filtered, focal_zcta)
    geo_source = alt.Data(values=features)
    park_features = build_park_background_features(geojson_data, features)

    map_tooltips = [
        alt.Tooltip("properties.zcta_code:N", title="ZCTA"),
        alt.Tooltip("properties.neighborhood_name:N", title="Neighborhood"),
        alt.Tooltip("properties.borough:N", title="Borough"),
        alt.Tooltip("properties.coastal_group:N", title="Coastal Regime"),
        alt.Tooltip("properties.surface_temp_f:Q", title="Surface Temp (°F)"),
        alt.Tooltip("properties.vegetative_cover_pct:Q", title="Vegetative Cover (%)"),
        alt.Tooltip("properties.bldg_coverage_ratio:Q", title="Building Coverage (FAR)"),
        alt.Tooltip("properties.poverty_pct:Q", title="Poverty Rate (%)"),
        alt.Tooltip("properties.median_income_usd:Q", title="Median Income ($)", format=",.0f"),
    ]

    choropleth_layer = (
        alt.Chart(geo_source)
        .mark_geoshape()
        .encode(
            color=alt.Color(
                "properties.surface_temp_f:Q",
                scale=alt.Scale(scheme="yelloworangered"),
                title="Surface Temp (°F)",
            ),
            stroke=alt.condition("datum.properties.is_focal", alt.value("#facc15"), alt.value("#0f172a")),
            strokeWidth=alt.condition("datum.properties.is_focal", alt.value(3.2), alt.value(0.6)),
            tooltip=map_tooltips,
        )
        .project(type="mercator")
    )

    if park_features:
        park_layer = (
            alt.Chart(alt.Data(values=park_features))
            .mark_geoshape(fill="#334155", fillOpacity=0.65, stroke="#475569", strokeWidth=0.8)
            .encode(
                tooltip=[
                    alt.Tooltip("properties.label:N", title="Area"),
                    alt.Tooltip("properties.note:N", title="Note"),
                ]
            )
            .project(type="mercator")
        )
        base_map_layer = park_layer + choropleth_layer
    else:
        base_map_layer = choropleth_layer

    map_layers = base_map_layer

    if overlay_mode == OV_VEG:
        df_veg = df_filtered.dropna(subset=["centroid_lat", "centroid_lon", "vegetative_cover_pct"]).copy()
        df_veg["is_focal"] = df_veg["zcta"] == focal_zcta
        veg_overlay = (
            alt.Chart(df_veg)
            .mark_point(
                shape=HEX_SVG_PATH,
                filled=True,
                color="#0284c7",
                stroke="#f8fafc",
                strokeWidth=1.0,
                opacity=0.88,
            )
            .encode(
                longitude="centroid_lon:Q",
                latitude="centroid_lat:Q",
                size=alt.Size(
                    "vegetative_cover_pct:Q",
                    scale=alt.Scale(range=[35, 520]),
                    title="Vegetative Cover (%)",
                ),
                tooltip=[
                    alt.Tooltip("zcta:N", title="ZCTA"),
                    alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
                    alt.Tooltip("coastal_group:N", title="Coastal Regime"),
                    alt.Tooltip("vegetative_cover_pct:Q", title="Vegetative Cover (%)", format=".1f"),
                    alt.Tooltip("surface_temp_f:Q", title="Surface Temp (°F)", format=".2f"),
                ],
            )
            .project(type="mercator")
        )
        map_layers = (base_map_layer + veg_overlay).resolve_scale(size="independent")

    elif overlay_mode == OV_RING:
        df_rings = df_filtered.dropna(subset=["centroid_lat", "centroid_lon", "poverty_pct"]).copy()
        df_rings["is_focal"] = df_rings["zcta"] == focal_zcta
        ring_overlay = (
            alt.Chart(df_rings)
            .mark_point(shape="circle", filled=False, strokeWidth=2.3, opacity=0.92)
            .encode(
                longitude="centroid_lon:Q",
                latitude="centroid_lat:Q",
                size=alt.Size(
                    "poverty_pct:Q",
                    scale=alt.Scale(range=[45, 520]),
                    title="Poverty Rate Ring (%)",
                ),
                stroke=alt.condition("datum.is_focal", alt.value("#facc15"), alt.value("#38bdf8")),
                tooltip=[
                    alt.Tooltip("zcta:N", title="ZCTA"),
                    alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
                    alt.Tooltip("coastal_group:N", title="Coastal Regime"),
                    alt.Tooltip("poverty_pct:Q", title="Poverty Rate (%)", format=".1f"),
                    alt.Tooltip("median_income_usd:Q", title="Median Income ($)", format=",.0f"),
                    alt.Tooltip("surface_temp_f:Q", title="Surface Temp (°F)", format=".2f"),
                ],
            )
            .project(type="mercator")
        )
        map_layers = (base_map_layer + ring_overlay).resolve_scale(size="independent")

    elif overlay_mode == OV_BLDG:
        df_bldg = df_filtered.dropna(subset=["centroid_lat", "centroid_lon", "bldg_coverage_ratio"]).copy()
        df_bldg["is_focal"] = df_bldg["zcta"] == focal_zcta
        bldg_overlay = (
            alt.Chart(df_bldg)
            .mark_point(shape="square", filled=False, strokeWidth=2.2, opacity=0.92)
            .encode(
                longitude="centroid_lon:Q",
                latitude="centroid_lat:Q",
                size=alt.Size(
                    "bldg_coverage_ratio:Q",
                    scale=alt.Scale(range=[45, 540]),
                    title="Building Coverage (FAR)",
                ),
                stroke=alt.condition("datum.is_focal", alt.value("#facc15"), alt.value("#a855f7")),
                tooltip=[
                    alt.Tooltip("zcta:N", title="ZCTA"),
                    alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
                    alt.Tooltip("coastal_group:N", title="Coastal Regime"),
                    alt.Tooltip("bldg_coverage_ratio:Q", title="Building Coverage (FAR)", format=".2f"),
                    alt.Tooltip("mean_numfloors:Q", title="Mean Floors", format=".1f"),
                    alt.Tooltip("surface_temp_f:Q", title="Surface Temp (°F)", format=".2f"),
                ],
            )
            .project(type="mercator")
        )
        map_layers = (base_map_layer + bldg_overlay).resolve_scale(size="independent")

    v1_focal_suffix = f" (Gold Outline = Focal ZCTA {focal_zcta})" if focal_zcta != "None" else ""
    st.altair_chart(
        map_layers.properties(
            height=520,
            title=f"Base: Satellite Surface Temp (°F) | Overlay: {overlay_mode}{v1_focal_suffix}",
        ),
        width="stretch",
    )


# ==========================================
# View 3: Interactive Factor-Switching & Stratified Regression Plot
# ==========================================
with col_v3:
    st.markdown("#### View 3: Factor-Switching & Stratified Regression Plot")

    CANDIDATE_DRIVERS = {
        "Vegetative Cover (%)": ("vegetative_cover_pct", "Total Vegetative Cover (Parks, Yards & Trees, %)"),
        "Building Coverage (FAR)": ("bldg_coverage_ratio", "Building Coverage Ratio (Bldg/Lot FAR)"),
        "Poverty Rate (%)": ("poverty_pct", "U.S. Census ACS Poverty Rate (%)"),
        "Median Income ($)": ("median_income_usd", "U.S. Census ACS Median Household Income (USD)"),
    }

    chosen_driver_key = st.segmented_control(
        "1) Toggle Candidate X-Axis Driver",
        options=list(CANDIDATE_DRIVERS.keys()),
        default="Vegetative Cover (%)",
        label_visibility="collapsed",
    )
    if not chosen_driver_key:
        chosen_driver_key = "Vegetative Cover (%)"

    STRAT_COASTAL = "Coastal vs. Inland (Is_Coastal)"
    STRAT_BORO = "By Borough (5 Boroughs)"
    STRAT_CITY = "Citywide Baseline Only"

    strat_mode = st.segmented_control(
        "2) Toggle Stratified Regression Mode",
        options=[STRAT_COASTAL, STRAT_BORO, STRAT_CITY],
        default=STRAT_COASTAL,
        label_visibility="collapsed",
    )
    if not strat_mode:
        strat_mode = STRAT_COASTAL

    x_col, x_title = CANDIDATE_DRIVERS[chosen_driver_key]
    y_col = "surface_temp_f"

    df_reg = df_filtered.dropna(subset=[x_col, y_col]).copy()
    df_reg["is_focal"] = df_reg["zcta"] == focal_zcta

    if len(df_reg) >= 3 and df_reg[x_col].std() > 0:
        city_slope, city_int = np.polyfit(df_reg[x_col], df_reg[y_col], 1)
        city_r = float(df_reg[[x_col, y_col]].corr().iloc[0, 1])
    else:
        city_slope, city_int, city_r = 0.0, float(df_reg[y_col].mean()), 0.0

    df_reg["pred_temp_f"] = city_slope * df_reg[x_col] + city_int
    group_col = "coastal_group" if strat_mode == STRAT_COASTAL else ("borough" if strat_mode == STRAT_BORO else None)

    if group_col is not None:
        for g_val, g_df in df_reg.groupby(group_col):
            if len(g_df) >= 3 and g_df[x_col].std() > 0:
                gs, gi = np.polyfit(g_df[x_col], g_df[y_col], 1)
                df_reg.loc[g_df.index, "pred_temp_f"] = gs * g_df[x_col] + gi

    df_reg["residual_f"] = df_reg[y_col] - df_reg["pred_temp_f"]

    # Focal ZCTA Quantitative Residual Diagnostic Banner
    df_focal_pt = df_reg[df_reg["is_focal"]].copy()
    if not df_focal_pt.empty:
        fr = df_focal_pt.iloc[0]
        res_f = float(fr["residual_f"])
        eff_label = "Cooling Outperformer (Below Stratum Baseline)" if res_f <= 0 else "Heat Retention Anomaly (Above Stratum Baseline)"
        grp_tag = fr["coastal_group"] if strat_mode == STRAT_COASTAL else fr["borough"]
        st.markdown(
            f"""<div class="diag-banner">
            <b>Focal ZCTA {focal_zcta} ({fr['neighborhood_name']} · {grp_tag})</b> —
            {chosen_driver_key}: <b>{fr[x_col]:,.2f}</b> |
            Observed Temp: <b>{fr['surface_temp_f']:.2f}°F</b> vs. Stratum Expected: <b>{fr['pred_temp_f']:.2f}°F</b> →
            Residual: <b style="color:{'#4ade80' if res_f <= 0 else '#f87171'};">{res_f:+.2f}°F ({eff_label})</b>
            </div>""",
            unsafe_allow_html=True,
        )

    if strat_mode == STRAT_COASTAL:
        color_field = "coastal_group:N"
        color_title = "Coastal Regime"
        color_domain = list(COASTAL_COLORS.keys())
        color_range = list(COASTAL_COLORS.values())
    else:
        color_field = "borough:N"
        color_title = "Borough"
        color_domain = list(BOROUGH_COLORS.keys())
        color_range = list(BOROUGH_COLORS.values())

    pts_layer = (
        alt.Chart(df_reg)
        .mark_circle(size=85, opacity=0.84, stroke="#0f172a", strokeWidth=0.7)
        .encode(
            x=alt.X(f"{x_col}:Q", title=x_title, scale=alt.Scale(zero=False)),
            y=alt.Y("surface_temp_f:Q", title="Daytime Summer Surface Temp (°F)", scale=alt.Scale(zero=False)),
            color=alt.Color(color_field, scale=alt.Scale(domain=color_domain, range=color_range), title=color_title),
            tooltip=[
                alt.Tooltip("zcta:N", title="ZCTA"),
                alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
                alt.Tooltip("borough:N", title="Borough"),
                alt.Tooltip("coastal_group:N", title="Coastal Regime"),
                alt.Tooltip(f"{x_col}:Q", title=x_title, format=",.2f"),
                alt.Tooltip("surface_temp_f:Q", title="Observed Surface Temp (°F)", format=".2f"),
                alt.Tooltip("pred_temp_f:Q", title="Stratum Expected Temp (°F)", format=".2f"),
                alt.Tooltip("residual_f:Q", title="Temperature Residual (°F)", format="+.2f"),
            ],
        )
    )

    is_city_only = strat_mode == STRAT_CITY
    city_ols_layer = (
        alt.Chart(df_reg)
        .transform_regression(x_col, y_col)
        .mark_line(
            color="#e11d48" if is_city_only else "#94a3b8",
            strokeDash=[6, 4],
            strokeWidth=3.2 if is_city_only else 2.0,
            opacity=1.0 if is_city_only else 0.85,
        )
        .encode(x=f"{x_col}:Q", y="surface_temp_f:Q")
    )

    reg_layers = pts_layer + city_ols_layer

    if group_col is not None:
        strat_ols_layer = (
            alt.Chart(df_reg)
            .transform_regression(x_col, y_col, groupby=[group_col])
            .mark_line(strokeWidth=3.0, opacity=0.95)
            .encode(
                x=f"{x_col}:Q",
                y="surface_temp_f:Q",
                color=alt.Color(color_field, scale=alt.Scale(domain=color_domain, range=color_range)),
            )
        )
        reg_layers = reg_layers + strat_ols_layer

    if not df_focal_pt.empty:
        res_rule_layer = (
            alt.Chart(df_focal_pt)
            .mark_rule(color="#facc15", strokeWidth=3.2, strokeDash=[3, 2])
            .encode(x=f"{x_col}:Q", y="pred_temp_f:Q", y2="surface_temp_f:Q")
        )
        focal_diamond = (
            alt.Chart(df_focal_pt)
            .mark_point(shape="diamond", size=330, color="#facc15", filled=True, stroke="#0f172a", strokeWidth=1.5)
            .encode(x=f"{x_col}:Q", y="surface_temp_f:Q")
        )
        reg_layers = reg_layers + res_rule_layer + focal_diamond

    v3_subtitle = (
        f"Dashed = Citywide Baseline (r = {city_r:+.2f})"
        if is_city_only
        else f"Solid = Stratum Slopes | Dashed = Citywide Baseline (r = {city_r:+.2f})"
    )
    if focal_zcta != "None":
        v3_subtitle += " | Gold Rule = Focal Residual"

    st.altair_chart(
        reg_layers.properties(
            height=330,
            title=alt.TitleParams(
                text=f"OLS Regression Fit: {strat_mode}",
                subtitle=v3_subtitle,
            ),
        ),
        width="stretch",
    )

    # Stratified Regression Summary Table (Coastal vs. Inland or 5 Boroughs)
    summary_group_col = "coastal_group" if strat_mode == STRAT_COASTAL else "borough"
    driver_short = chosen_driver_key
    slope_rows = []
    for g_name, sub_g in df_reg.groupby(summary_group_col):
        if len(sub_g) >= 3 and sub_g[x_col].std() > 0:
            g_s, g_i = np.polyfit(sub_g[x_col], sub_g[y_col], 1)
            g_r = float(sub_g[[x_col, y_col]].corr().iloc[0, 1])
            slope_rows.append(
                {
                    "Stratum": g_name,
                    "ZCTAs": len(sub_g),
                    "Mean Temp (°F)": f"{sub_g[y_col].mean():.2f}",
                    f"Mean {driver_short}": f"{sub_g[x_col].mean():,.1f}",
                    "Slope (Δ°F / unit)": f"{g_s:+.4f}" if abs(g_s) < 0.01 else f"{g_s:+.3f}",
                    "Intercept (°F)": f"{g_i:.2f}",
                    "Pearson r": f"{g_r:+.2f}",
                }
            )
    if slope_rows:
        st.dataframe(pd.DataFrame(slope_rows), hide_index=True, width="stretch")

st.markdown("---")

# ==========================================
# BOTTOM ROW: View 2 (Normalized Parallel Coordinates Plot)
# ==========================================
st.markdown(
    "#### View 2: Normalized Parallel Coordinates Plot (Multi-Factor Co-Linearity & Regime Profile Shifts)"
)

dim_order = list(CORE_FACTORS.keys())
raw_cols = [v[0] for v in CORE_FACTORS.values()]

df_pcp = df_filtered.dropna(subset=raw_cols).copy()
for label, (col, _) in CORE_FACTORS.items():
    cmin = df_master[col].min()
    cmax = df_master[col].max()
    denom = (cmax - cmin) if (cmax > cmin) else 1.0
    df_pcp[label] = ((df_pcp[col] - cmin) / denom).clip(0.0, 1.0)

pcp_group_col = "coastal_group" if strat_mode == STRAT_COASTAL else "borough"
pcp_color_field = f"{pcp_group_col}:N"
pcp_domain = list(COASTAL_COLORS.keys()) if strat_mode == STRAT_COASTAL else list(BOROUGH_COLORS.keys())
pcp_range = list(COASTAL_COLORS.values()) if strat_mode == STRAT_COASTAL else list(BOROUGH_COLORS.values())
pcp_legend_title = "Coastal Regime" if strat_mode == STRAT_COASTAL else "Borough"

df_pcp_long = df_pcp.melt(
    id_vars=["zcta", "neighborhood_name", "borough", "coastal_group"],
    value_vars=dim_order,
    var_name="Factor_Axis",
    value_name="Normalized_Value",
)
df_pcp_long["is_focal"] = df_pcp_long["zcta"] == focal_zcta
df_group_profile = df_pcp_long.groupby([pcp_group_col, "Factor_Axis"], as_index=False)["Normalized_Value"].mean()

pcp_individual = (
    alt.Chart(df_pcp_long)
    .mark_line(opacity=0.18, strokeWidth=1.1)
    .encode(
        x=alt.X("Factor_Axis:N", sort=dim_order, title=None, axis=alt.Axis(labelAngle=0, labelFontWeight="bold")),
        y=alt.Y(
            "Normalized_Value:Q",
            title="Min-Max Normalized Score (0 = NYC Min, 1 = NYC Max)",
            scale=alt.Scale(domain=[0, 1]),
        ),
        color=alt.Color(pcp_color_field, scale=alt.Scale(domain=pcp_domain, range=pcp_range), title=pcp_legend_title),
        detail="zcta:N",
        tooltip=[
            alt.Tooltip("zcta:N", title="ZCTA"),
            alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
            alt.Tooltip("borough:N", title="Borough"),
            alt.Tooltip("coastal_group:N", title="Coastal Regime"),
            alt.Tooltip("Factor_Axis:N", title="Factor"),
            alt.Tooltip("Normalized_Value:Q", title="Normalized Score", format=".2f"),
        ],
    )
)

pcp_centroids = (
    alt.Chart(df_group_profile)
    .mark_line(point=alt.OverlayMarkDef(size=75), strokeWidth=3.6, opacity=0.95)
    .encode(
        x=alt.X("Factor_Axis:N", sort=dim_order),
        y="Normalized_Value:Q",
        color=alt.Color(pcp_color_field, scale=alt.Scale(domain=pcp_domain, range=pcp_range)),
        tooltip=[
            alt.Tooltip(pcp_color_field, title="Stratum Mean Profile"),
            alt.Tooltip("Factor_Axis:N", title="Factor"),
            alt.Tooltip("Normalized_Value:Q", title="Mean Normalized Score", format=".2f"),
        ],
    )
)

pcp_focal_line = (
    alt.Chart(df_pcp_long[df_pcp_long["is_focal"]])
    .mark_line(point=alt.OverlayMarkDef(size=115, color="#facc15"), color="#facc15", strokeWidth=4.5)
    .encode(
        x=alt.X("Factor_Axis:N", sort=dim_order),
        y="Normalized_Value:Q",
        tooltip=[
            alt.Tooltip("zcta:N", title="Focal ZCTA"),
            alt.Tooltip("neighborhood_name:N", title="Neighborhood"),
            alt.Tooltip("coastal_group:N", title="Coastal Regime"),
            alt.Tooltip("Factor_Axis:N", title="Factor"),
            alt.Tooltip("Normalized_Value:Q", title="Normalized Score", format=".2f"),
        ],
    )
)

v2_focal_suffix = f", Gold = Focal ZCTA {focal_zcta}" if focal_zcta != "None" else ""
st.altair_chart(
    (pcp_individual + pcp_centroids + pcp_focal_line).properties(
        height=340,
        title=f"Five-Factor Normalized Parallel Coordinates (Colored by {pcp_legend_title}; Bold Lines = Stratum Means{v2_focal_suffix})",
    ),
    width="stretch",
)
