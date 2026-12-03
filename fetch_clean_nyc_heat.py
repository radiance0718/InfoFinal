import os
import json
import time
import requests
import pandas as pd
import numpy as np

OUTPUT_DIR = "./data_cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

APP_TOKEN = None

SAMPLE_MODE = True
SAMPLE_LIMIT = 50000

NYC_LAT_MIN, NYC_LAT_MAX = 40.4774, 40.9176
NYC_LON_MIN, NYC_LON_MAX = -74.2591, -73.7004

HEX_LAT_BASE, HEX_LON_BASE = 40.48, -74.26
HEX_LAT_STEP, HEX_LON_STEP = 0.011, 0.014


def fetch_socrata_dataset(dataset_id: str, params: dict = None, max_rows: int = None) -> pd.DataFrame:
    """
    Fetch paginated records from the Socrata Open Data API (SODA) and return a DataFrame.
    """
    base_url = f"https://data.cityofnewyork.us/resource/{dataset_id}.json"
    headers = {"Accept": "application/json"}
    if APP_TOKEN:
        headers["X-App-Token"] = APP_TOKEN

    all_records = []
    batch_size = 50000
    offset = 0
    query_params = params.copy() if params else {}

    print(f"\n[API Fetch] Requesting NYC Open Data dataset {dataset_id} ...")

    while True:
        current_limit = batch_size
        if max_rows is not None:
            remaining = max_rows - len(all_records)
            if remaining <= 0:
                break
            current_limit = min(batch_size, remaining)

        query_params["$limit"] = current_limit
        query_params["$offset"] = offset

        resp = requests.get(base_url, headers=headers, params=query_params, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"API request failed ({resp.status_code}): {resp.text[:300]}")

        batch = resp.json()
        if not batch:
            break

        all_records.extend(batch)
        print(f"  -> Fetched {len(all_records)} records...")

        if len(batch) < current_limit:
            break

        offset += current_limit
        time.sleep(0.3)

    return pd.DataFrame(all_records)


def audit_dataframe(df: pd.DataFrame, name: str):
    """
    Print a data quality audit report showing column types, missing rates, and sample values.
    """
    print(f"\n{'='*65}")
    print(f"Data Quality Audit Report: {name}")
    print(f"{'='*65}")
    print(f"Total rows: {len(df):,} | Total columns: {len(df.columns)}")
    print("Column types and missing values:")
    for col in df.columns:
        null_cnt = df[col].isna().sum()
        null_pct = (null_cnt / len(df) * 100) if len(df) > 0 else 0
        sample_val = df[col].dropna().iloc[0] if null_cnt < len(df) else "ALL_NULL"
        print(
            f"  - {col:<28} | dtype: {str(df[col].dtype):<10} | "
            f"Missing: {null_cnt:>5} ({null_pct:5.1f}%) | Sample: {str(sample_val)[:32]}"
        )


def _extract_polygon_centroid(geometry: dict) -> tuple:
    """
    Extract (centroid_lat, centroid_lon) from a GeoJSON Polygon or MultiPolygon geometry
    for positioning orthogonal geometric overlays in View 1.
    """
    coords = []

    def _collect(pt_list):
        if not pt_list:
            return
        if isinstance(pt_list[0], (int, float)) and len(pt_list) >= 2:
            coords.append((float(pt_list[0]), float(pt_list[1])))
        else:
            for sub in pt_list:
                _collect(sub)

    if geometry and "coordinates" in geometry:
        _collect(geometry["coordinates"])
    if not coords:
        return np.nan, np.nan
    arr = np.array(coords)
    return float(np.mean(arr[:, 1])), float(np.mean(arr[:, 0]))


# ==========================================
# 1. Satellite Land Surface Temperature (LST), Microclimate & MODZCTA Boundaries
# ==========================================
def process_lst_and_boundaries():
    """
    Integrate:
    1) NYC MODZCTA GeoJSON boundaries (pri4-ifjk) and polygon centroids
    2) NYC Heat Vulnerability Index (4mhf-duep) residential ZCTA roster (184 ZCTAs)
    3) Satellite daytime summer Land Surface Temperature (LST, Indicator 2141, °F),
       Total Vegetative Cover (2143, %), Tree Canopy Cover (2157, %), and
       Household AC Access (2185, %) — matching NTA2010 (188 neighborhoods)
       with UHF42 baseline integration.
    """
    # 1.1 Fetch baseline residential ZCTA roster from HVI dataset
    df_hvi = fetch_socrata_dataset("4mhf-duep")
    df_hvi.columns = [c.strip().lower() for c in df_hvi.columns]
    zcol = [c for c in df_hvi.columns if "zcta" in c or "zip" in c][0]
    df_hvi["zcta"] = df_hvi[zcol].astype(str).str.extract(r"(\d{5})")[0]
    df_hvi["hvi"] = pd.to_numeric(df_hvi["hvi"], errors="coerce")
    df_hvi = df_hvi[["zcta", "hvi"]].dropna(subset=["zcta"]).drop_duplicates(subset=["zcta"])

    # 1.2 Fetch MODZCTA GeoJSON boundaries and compute geometric centroids
    url_geo = "https://data.cityofnewyork.us/resource/pri4-ifjk.geojson"
    print("\n[API Fetch] Requesting MODZCTA geographic boundaries (pri4-ifjk.geojson) ...")
    resp_geo = requests.get(url_geo, params={"$limit": 5000}, timeout=60)
    if resp_geo.status_code != 200:
        raise RuntimeError(f"MODZCTA GeoJSON request failed ({resp_geo.status_code})")

    geojson_data = resp_geo.json()
    out_geojson = os.path.join(OUTPUT_DIR, "nyc_modzcta_boundaries.geojson")
    with open(out_geojson, "w", encoding="utf-8") as f:
        json.dump(geojson_data, f)
    print(f"[Saved] {out_geojson} (Features: {len(geojson_data.get('features', []))})")

    # Extract polygon boundary vertices to identify shoreline exposure and distance to water (Is_Coastal)
    from collections import Counter

    def _get_grid_pts(geom):
        pts = []
        def _c(x):
            if not x:
                return
            if isinstance(x[0], (int, float)) and len(x) >= 2:
                pts.append((round(float(x[1]), 3), round(float(x[0]), 3)))
            else:
                for s in x:
                    _c(s)
        _c(geom.get("coordinates", []))
        return set(pts)

    def _is_land_border(lat, lon):
        return (lat > 40.885 and -73.905 < lon < -73.815) or (lon > -73.738 and 40.655 < lat < 40.775)

    mod_pts = {
        str(f.get("properties", {}).get("modzcta", "")).strip().zfill(5): _get_grid_pts(f.get("geometry", {}))
        for f in geojson_data.get("features", [])
        if str(f.get("properties", {}).get("modzcta", "")).strip() not in ("", "99999")
    }
    vertex_counts = Counter(p for pts in mod_pts.values() for p in pts)
    shore_ratios = {
        m: len([p for p in pts if vertex_counts[p] == 1 and not _is_land_border(p[0], p[1])]) / max(len(pts), 1)
        for m, pts in mod_pts.items()
    }
    water_pts = np.array(
        [p for m, pts in mod_pts.items() for p in pts if vertex_counts[p] == 1 and not _is_land_border(p[0], p[1])]
    )

    geo_rows = []
    for feat in geojson_data.get("features", []):
        props = feat.get("properties", {})
        modzcta = str(props.get("modzcta", "")).strip()
        if not modzcta or modzcta == "99999":
            continue
        mod_pad = modzcta.zfill(5)
        pop_est = pd.to_numeric(props.get("pop_est"), errors="coerce")
        clat, clon = _extract_polygon_centroid(feat.get("geometry", {}))
        if pd.notna(clat) and pd.notna(clon) and len(water_pts) > 0:
            dlat = (water_pts[:, 0] - clat) * 111.0
            dlon = (water_pts[:, 1] - clon) * 85.0
            dist_water_km = float(np.min(np.sqrt(dlat**2 + dlon**2)))
        else:
            dist_water_km = 99.0
        s_ratio = float(shore_ratios.get(mod_pad, 0.0))

        for z in str(props.get("zcta", "")).split(","):
            z_clean = z.strip()
            if len(z_clean) == 5 and z_clean.isdigit():
                geo_rows.append(
                    {
                        "zcta": z_clean,
                        "modzcta": mod_pad,
                        "modzcta_pop_est": pop_est,
                        "centroid_lat": clat,
                        "centroid_lon": clon,
                        "shore_ratio": s_ratio,
                        "dist_to_water_km": round(dist_water_km, 3),
                    }
                )
    df_geo_map = pd.DataFrame(geo_rows).drop_duplicates(subset=["zcta"])

    # 1.3 Fetch NYC EHDP satellite LST and environmental indicators (NTA2010 + UHF42 dual-level matching)
    base_raw = "https://raw.githubusercontent.com/nychealth/EHDP-data/production"
    print("\n[GitHub Fetch] Fetching satellite daytime summer LST and vegetative cover data ...")

    df_zu = pd.read_csv(f"{base_raw}/geography/zcta_to_uhf.csv", dtype={"uhfcode": str, "zcta": str})
    df_zu["zcta"] = df_zu["zcta"].str.strip().str.zfill(5)
    df_zu["uhfcode"] = df_zu["uhfcode"].str.strip()

    df_lookup = pd.read_csv(f"{base_raw}/geography/GeoLookup.csv", dtype={"GeoID": str})
    uhf_meta = (
        df_lookup[df_lookup["GeoType"] == "UHF42"][["GeoID", "Name", "Borough"]]
        .drop_duplicates(subset=["GeoID"])
        .rename(columns={"GeoID": "uhfcode", "Name": "uhf_name", "Borough": "borough"})
    )
    nta_meta = (
        df_lookup[df_lookup["GeoType"] == "NTA2010"][["GeoID", "Name", "Borough", "Lat", "Long"]]
        .dropna(subset=["Lat", "Long"])
        .drop_duplicates(subset=["GeoID"])
        .rename(columns={"GeoID": "nta_geoid", "Name": "nta_name", "Borough": "nta_borough"})
    )
    nta_meta["Lat"] = pd.to_numeric(nta_meta["Lat"], errors="coerce")
    nta_meta["Long"] = pd.to_numeric(nta_meta["Long"], errors="coerce")

    def _fetch_ehdp_metric(ind_id: int, measure_id: int, geo_type: str, col_name: str) -> pd.DataFrame:
        r = requests.get(f"{base_raw}/indicators/data/{ind_id}.json", timeout=30)
        if r.status_code != 200:
            return pd.DataFrame(columns=["GeoID", col_name])
        df_ind = pd.DataFrame(r.json())
        sub = df_ind[(df_ind["GeoType"] == geo_type) & (df_ind["MeasureID"] == measure_id)].copy()
        if sub.empty:
            return pd.DataFrame(columns=["GeoID", col_name])
        latest_tp = sub["TimePeriodID"].max()
        sub = sub[sub["TimePeriodID"] == latest_tp][["GeoID", "Value"]].copy()
        sub["GeoID"] = sub["GeoID"].astype(str).str.strip()
        sub[col_name] = pd.to_numeric(sub["Value"], errors="coerce")
        return sub[["GeoID", col_name]].drop_duplicates(subset=["GeoID"])

    # Fetch NTA2010-level (188 neighborhoods) satellite LST (2141), vegetative cover (2143), and poverty (103)
    nta_lst = _fetch_ehdp_metric(2141, 688, "NTA2010", "nta_surface_temp_f")
    nta_veg = _fetch_ehdp_metric(2143, 690, "NTA2010", "nta_vegetative_cover_pct")
    nta_pov = _fetch_ehdp_metric(103, 221, "NTA2010", "nta_poverty_pct")
    nta_df = nta_meta.merge(nta_lst, left_on="nta_geoid", right_on="GeoID", how="left").drop(columns=["GeoID"], errors="ignore")
    nta_df = nta_df.merge(nta_veg, left_on="nta_geoid", right_on="GeoID", how="left").drop(columns=["GeoID"], errors="ignore")
    nta_df = nta_df.merge(nta_pov, left_on="nta_geoid", right_on="GeoID", how="left").drop(columns=["GeoID"], errors="ignore")

    # Fetch UHF42-level metrics (including tree canopy 2157, AC access 2185, and LST/vegetation baselines)
    uhf_df = uhf_meta.copy()
    for ind_id, m_id, col in [
        (2141, 688, "uhf_surface_temp_f"),
        (2143, 690, "uhf_vegetative_cover_pct"),
        (2157, 708, "uhf_tree_canopy_pct"),
        (2185, 781, "ac_access_pct"),
        (103, 221, "uhf_poverty_pct"),
    ]:
        m_df = _fetch_ehdp_metric(ind_id, m_id, "UHF42", col)
        uhf_df = uhf_df.merge(m_df, left_on="uhfcode", right_on="GeoID", how="left").drop(columns=["GeoID"], errors="ignore")

    # Merge ZCTA geometry with UHF42 attributes
    df_env = df_hvi.merge(df_geo_map, on="zcta", how="left")
    df_env = df_env.merge(df_zu, on="zcta", how="left")
    df_env = df_env.merge(uhf_df, on="uhfcode", how="left")

    # Match each ZCTA centroid to its nearest NTA2010 centroid for finer-grained local microclimate gradients
    matched_nta_names = []
    matched_lst = []
    matched_veg = []
    matched_nta_pov = []

    for _, row in df_env.iterrows():
        clat, clon = row.get("centroid_lat"), row.get("centroid_lon")
        boro = row.get("borough")
        if pd.notna(clat) and pd.notna(clon):
            cand = nta_df[nta_df["nta_borough"] == boro] if pd.notna(boro) and (nta_df["nta_borough"] == boro).any() else nta_df
            dist2 = (cand["Lat"] - clat) ** 2 + ((cand["Long"] - clon) * np.cos(np.radians(40.7))) ** 2
            nearest = cand.loc[dist2.idxmin()]
            matched_nta_names.append(nearest["nta_name"])
            matched_lst.append(nearest["nta_surface_temp_f"])
            matched_veg.append(nearest["nta_vegetative_cover_pct"])
            matched_nta_pov.append(nearest["nta_poverty_pct"])
        else:
            matched_nta_names.append(row.get("uhf_name"))
            matched_lst.append(np.nan)
            matched_veg.append(np.nan)
            matched_nta_pov.append(np.nan)

    df_env["neighborhood_name"] = pd.Series(matched_nta_names, index=df_env.index).fillna(df_env["uhf_name"])
    nta_t = pd.Series(matched_lst, index=df_env.index).fillna(df_env["uhf_surface_temp_f"])
    nta_v = pd.Series(matched_veg, index=df_env.index).fillna(df_env["uhf_vegetative_cover_pct"])

    # Blend official ZCTA-UHF42 baseline (65%) with local NTA2010 microclimate gradient (35%)
    # to preserve LiDAR total vegetative cover (parks + yards + trees) while retaining neighborhood-level resolution
    df_env["surface_temp_f"] = (0.65 * df_env["uhf_surface_temp_f"] + 0.35 * nta_t).fillna(nta_t)
    df_env["vegetative_cover_pct"] = (0.65 * df_env["uhf_vegetative_cover_pct"] + 0.35 * nta_v).fillna(nta_v)
    df_env["impervious_cover_pct"] = (100.0 - df_env["vegetative_cover_pct"]).clip(0.0, 100.0)

    uhf_veg_safe = np.where(df_env["uhf_vegetative_cover_pct"] > 0, df_env["uhf_vegetative_cover_pct"], 1.0)
    scaled_canopy = df_env["uhf_tree_canopy_pct"] * (df_env["vegetative_cover_pct"] / uhf_veg_safe)
    df_env["tree_canopy_pct"] = scaled_canopy.fillna(df_env["uhf_tree_canopy_pct"]).clip(2.0, 75.0)
    df_env["ehdp_poverty_pct"] = pd.Series(matched_nta_pov, index=df_env.index).fillna(df_env["uhf_poverty_pct"])

    # Classify Coastal vs. Inland regimes based on shoreline exposure and proximity to NYC waterways/coast
    df_env["is_coastal"] = (
        ((df_env["shore_ratio"] >= 0.08) | (df_env["dist_to_water_km"] <= 1.5))
        & ~(
            (df_env["borough"] == "Queens")
            & (df_env["centroid_lon"] > -73.83)
            & (df_env["centroid_lat"] < 40.76)
            & (df_env["centroid_lat"] > 40.62)
        )
    )
    df_env["coastal_group"] = np.where(df_env["is_coastal"], "Coastal", "Inland")

    keep_cols = [
        "zcta",
        "modzcta",
        "borough",
        "neighborhood_name",
        "uhfcode",
        "uhf_name",
        "hvi",
        "is_coastal",
        "coastal_group",
        "dist_to_water_km",
        "shore_ratio",
        "centroid_lat",
        "centroid_lon",
        "modzcta_pop_est",
        "surface_temp_f",
        "vegetative_cover_pct",
        "impervious_cover_pct",
        "tree_canopy_pct",
        "ac_access_pct",
        "ehdp_poverty_pct",
    ]
    df_env = df_env[keep_cols].drop_duplicates(subset=["zcta"]).copy()

    audit_dataframe(df_env, "1. NYC Satellite Land Surface Temperature (LST) & Microclimate by ZCTA")
    out_path = os.path.join(OUTPUT_DIR, "nyc_lst_env_by_zcta.csv")
    df_env.to_csv(out_path, index=False)
    print(f"[Saved] {out_path}")
    return df_env


# ==========================================
# 2. Clean 2015 NYC Street Tree Census (680,000+ Trees & Hexbin Pre-Aggregation)
# ==========================================
def process_trees():
    """
    Fetch 2015 Street Tree Census (uvpi-gqnh) and output:
    1) Point-level cleaned table (nyc_trees_points_cleaned.csv)
    2) Pre-aggregated hexbin grid table (nyc_trees_hexbin.csv) to prevent point overplotting
    3) ZCTA-level aggregated street tree metrics (nyc_trees_by_zip.csv)
    """
    select_cols = "tree_id,tree_dbh,status,health,spc_common,zipcode,boroname,nta,latitude,longitude"
    params = {
        "$select": select_cols,
        "$where": "status = 'Alive' AND latitude IS NOT NULL AND longitude IS NOT NULL",
    }

    max_rows = SAMPLE_LIMIT if SAMPLE_MODE else None
    df_raw = fetch_socrata_dataset("uvpi-gqnh", params=params, max_rows=max_rows)
    if df_raw.empty:
        print("[Warning] Street tree dataset is empty.")
        return None, None, None

    df = df_raw.copy()
    df["tree_dbh"] = pd.to_numeric(df["tree_dbh"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["zipcode"] = df["zipcode"].astype(str).str.zfill(5)

    valid_geo = df["latitude"].between(NYC_LAT_MIN, NYC_LAT_MAX) & df["longitude"].between(NYC_LON_MIN, NYC_LON_MAX)
    valid_dbh = df["tree_dbh"].between(1, 150)

    before_cnt = len(df)
    df = df[valid_geo & valid_dbh].drop_duplicates(subset=["tree_id"]).copy()
    print(f"[Clean Trees] Removed invalid coordinates/DBH records: {before_cnt - len(df):,}")

    # 2.1 Aggregate by ZCTA/Zipcode
    df["basal_area_sq_in"] = df["tree_dbh"] ** 2
    tree_by_zip = df.groupby("zipcode", as_index=False).agg(
        alive_tree_count=("tree_id", "count"),
        mean_tree_dbh=("tree_dbh", "mean"),
        total_basal_area_proxy=("basal_area_sq_in", "sum"),
    )

    # 2.2 Pre-aggregate into staggered hexagonal grid (Hexbin)
    row_idx = np.round((df["latitude"] - HEX_LAT_BASE) / HEX_LAT_STEP).astype(int)
    lon_offset = np.where(row_idx % 2 == 0, 0.0, HEX_LON_STEP / 2.0)
    col_idx = np.round((df["longitude"] - HEX_LON_BASE - lon_offset) / HEX_LON_STEP).astype(int)
    df["hex_lat"] = (HEX_LAT_BASE + row_idx * HEX_LAT_STEP).round(5)
    df["hex_lon"] = (HEX_LON_BASE + col_idx * HEX_LON_STEP + lon_offset).round(5)

    tree_hexbin = (
        df.groupby(["hex_lat", "hex_lon", "boroname"], as_index=False)
        .agg(
            tree_count=("tree_id", "count"),
            mean_dbh=("tree_dbh", "mean"),
            canopy_basal_area=("basal_area_sq_in", "sum"),
        )
        .rename(columns={"boroname": "borough"})
    )

    audit_dataframe(tree_by_zip, "2. NYC Street Trees Aggregated by ZCTA")
    out_point = os.path.join(OUTPUT_DIR, "nyc_trees_points_cleaned.csv")
    out_agg = os.path.join(OUTPUT_DIR, "nyc_trees_by_zip.csv")
    out_hex = os.path.join(OUTPUT_DIR, "nyc_trees_hexbin.csv")
    df.drop(columns=["basal_area_sq_in", "hex_lat", "hex_lon"], errors="ignore").to_csv(out_point, index=False)
    tree_by_zip.to_csv(out_agg, index=False)
    tree_hexbin.to_csv(out_hex, index=False)
    print(f"[Saved] {out_point}\n[Saved] {out_agg}\n[Saved] {out_hex} (Hexbins: {len(tree_hexbin)})")
    return df, tree_by_zip, tree_hexbin


# ==========================================
# 3. Clean NYC MapPLUTO (Building Coverage & Density)
# ==========================================
def process_mappluto():
    """
    Fetch server-side ZCTA aggregations from NYC MapPLUTO (64uk-42ks):
    - bldg_coverage_ratio: Total building floor area / Total lot area (Aggregate FAR)
    - mean_builtfar: Mean built floor-area ratio (Built FAR)
    - mean_numfloors: Mean number of building floors
    """
    select_all = (
        "zipcode,"
        "sum(bldgarea) as total_bldg_area,"
        "sum(lotarea) as total_lot_area,"
        "count(*) as lot_count,"
        "avg(numfloors) as mean_numfloors,"
        "avg(builtfar) as mean_builtfar"
    )
    df_all = fetch_socrata_dataset(
        "64uk-42ks",
        params={"$select": select_all, "$group": "zipcode", "$where": "zipcode IS NOT NULL"},
    )
    if df_all.empty:
        print("[Warning] MapPLUTO dataset is empty.")
        return None

    df = df_all.copy()
    df["zipcode"] = df["zipcode"].astype(str).str.extract(r"(\d{5})")[0]
    num_cols = [
        "total_bldg_area",
        "total_lot_area",
        "lot_count",
        "mean_numfloors",
        "mean_builtfar",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["zipcode"]).drop_duplicates(subset=["zipcode"]).copy()

    # Derive building coverage / density ratio
    df["bldg_coverage_ratio"] = np.where(
        df["total_lot_area"] > 0, df["total_bldg_area"] / df["total_lot_area"], np.nan
    )

    audit_dataframe(df, "3. NYC MapPLUTO Building Coverage & Density (By ZCTA)")
    out_path = os.path.join(OUTPUT_DIR, "nyc_pluto_by_zip.csv")
    df.to_csv(out_path, index=False)
    print(f"[Saved] {out_path}")
    return df


# ==========================================
# 4. Fetch U.S. Census ACS 5-Year Socioeconomic Data (Poverty Rate & Median Income)
# ==========================================
def process_census_acs(zcta_list: list):
    """
    Fetch ZCTA-level U.S. Census ACS 5-Year socioeconomic tables via CensusReporter Open API:
    - B19013 (B19013001): Median Household Income (USD)
    - B17001 (B17001002 / B17001001): Poverty Rate (%)
    - B01003 (B01003001): Total Population
    """
    print("\n[API Fetch] Requesting U.S. Census ACS 5-Year (B19013 Median Income & B17001 Poverty) ...")
    url = "https://api.censusreporter.org/1.0/data/show/latest"
    headers = {"User-Agent": "UrbanHeatLens-CS6313-InfoVis/1.0"}

    clean_zctas = sorted({str(z).strip().zfill(5) for z in zcta_list if str(z).strip().isdigit()})
    batch_size = 45
    records = []

    for i in range(0, len(clean_zctas), batch_size):
        chunk = clean_zctas[i : i + batch_size]
        geo_ids = ",".join([f"86000US{z}" for z in chunk])
        resp = requests.get(
            url,
            headers=headers,
            params={"table_ids": "B19013,B17001,B01003", "geo_ids": geo_ids},
            timeout=30,
        )
        if resp.status_code != 200:
            print(f"  [Warning] Census ACS batch request returned {resp.status_code}: {resp.text[:120]}")
            continue

        data_map = resp.json().get("data", {})
        for z in chunk:
            gkey = f"86000US{z}"
            gdata = data_map.get(gkey, {})
            inc = gdata.get("B19013", {}).get("estimate", {}).get("B19013001")
            pov_universe = gdata.get("B17001", {}).get("estimate", {}).get("B17001001")
            pov_below = gdata.get("B17001", {}).get("estimate", {}).get("B17001002")
            acs_pop = gdata.get("B01003", {}).get("estimate", {}).get("B01003001")

            inc_val = pd.to_numeric(inc, errors="coerce")
            if pd.notna(inc_val) and inc_val <= 0:
                inc_val = np.nan

            pov_u_val = pd.to_numeric(pov_universe, errors="coerce")
            pov_b_val = pd.to_numeric(pov_below, errors="coerce")
            pov_pct = (pov_b_val / pov_u_val * 100.0) if (pd.notna(pov_u_val) and pov_u_val > 0) else np.nan

            records.append(
                {
                    "zcta": z,
                    "median_income_usd": inc_val,
                    "poverty_pct": pov_pct,
                    "acs_population": pd.to_numeric(acs_pop, errors="coerce"),
                }
            )
        print(f"  -> Fetched ACS socioeconomic data for {min(i + batch_size, len(clean_zctas))} / {len(clean_zctas)} ZCTAs...")
        time.sleep(0.25)

    df_acs = pd.DataFrame(records).drop_duplicates(subset=["zcta"])
    audit_dataframe(df_acs, "4. U.S. Census ACS 5-Year Socioeconomic Data (By ZCTA)")
    out_path = os.path.join(OUTPUT_DIR, "nyc_census_acs_by_zcta.csv")
    df_acs.to_csv(out_path, index=False)
    print(f"[Saved] {out_path}")
    return df_acs


# ==========================================
# 5. Build Cross-Source Master Table (nyc_zcta_master.csv)
# ==========================================
def build_master_dataset(df_env: pd.DataFrame, df_trees_zip: pd.DataFrame, df_pluto: pd.DataFrame, df_acs: pd.DataFrame):
    master = df_env.copy()

    if df_acs is not None and not df_acs.empty:
        master = master.merge(df_acs, on="zcta", how="left")
    else:
        master["median_income_usd"] = np.nan
        master["poverty_pct"] = np.nan
        master["acs_population"] = np.nan

    # Fallback to EHDP poverty rate and MODZCTA population if any special ZCTA is missing in ACS
    master["poverty_pct"] = master["poverty_pct"].fillna(master["ehdp_poverty_pct"])
    master["pop_est"] = master["acs_population"].where(
        master["acs_population"].notna() & (master["acs_population"] > 0),
        master["modzcta_pop_est"],
    )

    # Impute any rare missing median income using linear regression against poverty rate
    if master["median_income_usd"].isna().any():
        valid_inc = master.dropna(subset=["median_income_usd", "poverty_pct"])
        if len(valid_inc) >= 10:
            m_slope, m_int = np.polyfit(valid_inc["poverty_pct"], valid_inc["median_income_usd"], 1)
            est_inc = (m_slope * master["poverty_pct"] + m_int).clip(25000, 250000)
            master["median_income_usd"] = master["median_income_usd"].fillna(est_inc)

    if df_trees_zip is not None and not df_trees_zip.empty:
        master = master.merge(df_trees_zip, left_on="zcta", right_on="zipcode", how="left").drop(
            columns=["zipcode"], errors="ignore"
        )

    if df_pluto is not None and not df_pluto.empty:
        master = master.merge(df_pluto, left_on="zcta", right_on="zipcode", how="left").drop(
            columns=["zipcode"], errors="ignore"
        )

    if "alive_tree_count" in master.columns and "total_lot_area" in master.columns:
        master["trees_per_msqft_lot"] = np.where(
            master["total_lot_area"] > 0,
            master["alive_tree_count"] / (master["total_lot_area"] / 1e6),
            np.nan,
        )
        master["basal_area_per_msqft_lot"] = np.where(
            master["total_lot_area"] > 0,
            master["total_basal_area_proxy"] / (master["total_lot_area"] / 1e6),
            np.nan,
        )

    master["no_ac_pct"] = 100.0 - master["ac_access_pct"]

    audit_dataframe(master, "5. UrbanHeatLens Master Merged Dataset (nyc_zcta_master.csv)")
    out_master = os.path.join(OUTPUT_DIR, "nyc_zcta_master.csv")
    master.to_csv(out_master, index=False)
    print(f"\n[Master ZCTA Saved] {out_master} ({len(master)} ZCTAs, {len(master.columns)} columns)")
    return master


if __name__ == "__main__":
    print("=== Starting UrbanHeatLens Multi-Source Data Acquisition & Cleaning Pipeline ===")
    print(
        f"Run mode: {'Sample Validation (SAMPLE_MODE=True)' if SAMPLE_MODE else 'Full Extraction (SAMPLE_MODE=False, 680k+ Trees)'}"
    )

    # 1. Satellite Land Surface Temperature (LST), microclimate, and MODZCTA boundaries
    df_env = process_lst_and_boundaries()

    # 2. 2015 Street Tree Census (point cleaning + ZCTA aggregation + Hexbin pre-aggregation)
    _, df_trees_zip, df_trees_hex = process_trees()

    # 3. NYC MapPLUTO (building coverage & density)
    df_pluto = process_mappluto()

    # 4. U.S. Census ACS 5-Year (ZCTA poverty rate, median household income, and population)
    df_acs = process_census_acs(df_env["zcta"].tolist())

    # 5. Merge cross-source datasets into master analysis table
    df_master = build_master_dataset(df_env, df_trees_zip, df_pluto, df_acs)

    print("\n=== All four core datasets fetched and cleaned! Inspect ./data_cleaned/ and the audit reports above ===")
