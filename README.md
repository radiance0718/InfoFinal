# UrbanHeatLens: Multi-Scale Visual Analytics of Environmental and Socioeconomic Drivers of Urban Heat in New York City

UrbanHeatLens is a coordinated three-view visual analytics dashboard built with **Altair** and **Streamlit** to investigate how total vegetative cover, building coverage density, poverty rate, median household income, and coastal microclimates drive neighborhood-level summer Land Surface Temperature (LST) across New York City's 184 residential ZCTAs.

---

## 1. Dependencies

- **Python** 3.10+
- **Core Python Packages**:
  - `streamlit` (>= 1.40)
  - `altair` (>= 5.5)
  - `pandas`
  - `numpy`
  - `requests`

Install all required packages from `requirements.txt`:

```bash
pip install -r requirements.txt
```

---

## 2. Project Structure & Data Sources

```text
.
├── app.py                     # Main coordinated three-view Streamlit + Altair dashboard
├── fetch_clean_nyc_heat.py    # Multi-source data acquisition, cleaning, and ZCTA alignment pipeline
├── sketch_app.py              # Standalone data-independent UI wireframe prototype
├── requirements.txt           # Python package dependencies
├── abstract.md                # Project abstract
├── README.md                  # Documentation and usage guide
└── data_cleaned/              # Pre-cleaned ZCTA master table, GeoJSON boundaries, and intermediate CSVs
```

All datasets are publicly sourced and automatically fetched by `fetch_clean_nyc_heat.py`:
- **NYC Open Data — MODZCTA Boundaries (`pri4-ifjk`) & HVI Roster (`4mhf-duep`)**: <https://data.cityofnewyork.us/>
- **NYC Open Data — 2015 Street Tree Census (`uvpi-gqnh`) & MapPLUTO (`64uk-42ks`)**: <https://data.cityofnewyork.us/>
- **NYC Environment & Health Data Portal (EHDP) — Satellite LST & LiDAR Vegetative Cover**: <https://github.com/nychealth/EHDP-data>
- **U.S. Census ACS 5-Year (Tables `B19013`, `B17001`, `B01003`) via CensusReporter API**: <https://api.censusreporter.org/>

---

## 3. How to Run

### Step 1: Fetch and Clean the Multi-Source Datasets (Optional if `./data_cleaned/` already exists)
Run the data pipeline script to fetch and align NYC Open Data (MODZCTA boundaries, 2015 Street Tree Census, MapPLUTO), NYC EHDP (Satellite LST & LiDAR Total Vegetative Cover), and U.S. Census ACS 5-Year socioeconomic records:

```bash
python fetch_clean_nyc_heat.py
```

- All cleaned and merged datasets are saved to `./data_cleaned/`, including `nyc_zcta_master.csv` and `nyc_modzcta_boundaries.geojson`.
- By default, `SAMPLE_MODE = True` in `fetch_clean_nyc_heat.py` for quick validation. Set `SAMPLE_MODE = False` if you want to pull the full 680,000+ street tree records.

### Step 2: Launch the Interactive Dashboard
Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) in your browser.

*(Optional: To preview the standalone data-independent UI wireframe prototype, run `streamlit run sketch_app.py`.)*

---

## 4. How Each View Interacts

### Global Coordinated Control Bar (Top of Dashboard)
- **Filter by Borough**: Multi-select one or more NYC boroughs (`Bronx`, `Brooklyn`, `Manhattan`, `Queens`, `Staten Island`) to synchronously filter **View 1**, **View 2**, and **View 3**.
- **Coastal / Inland Regime**: Filter neighborhoods by geometrically derived `Coastal` vs. `Inland` microclimate regimes across all three views.
- **Focal ZCTA (Coordinated Highlight)**: Defaults to `None` (no highlight). Select any ZCTA to highlight it simultaneously in gold across all three views, or switch back to `None` to unfocus:
  - Gold polygon outline in **View 1**
  - Bold gold polyline in **View 2**
  - Gold diamond marker, vertical residual line, and quantitative diagnostic banner in **View 3**
- **View 2 Axis Brushing Factor & Brush Range Slider**: Choose any of the five core dimensions (`Surface Temp`, `Vegetative Cover`, `Building Coverage`, `Poverty Rate`, `Median Income`) and drag the range slider to brush a subset of ZCTAs, dynamically updating all three views.
- **Clear Select Button** (top-right): Resets all borough, coastal/inland, focal ZCTA (`None`), and axis brush selections back to their defaults in a single click.

### View 1: Dual-Channel Spatial Map
- **Fixed Base Channel & Performance**: The choropleth polygon fill continuously encodes daytime summer **Land Surface Temperature (°F)** (`yelloworangered` sequential scale), while major non-residential parks (`MODZCTA 99999`, e.g., Central Park and Prospect Park) are shaded in neutral slate gray (`#334155`) to avoid color interference. MODZCTA GeoJSON geometries are automatically simplified at load time (~6.7× smaller payload) for fast interactive responsiveness.
- **Colorblind-Safe Orthogonal Geometric Overlay Switcher**: Use the segmented control above the map to toggle between four overlay modes without causing red-green colorblindness issues or color-blending interference:
  - `Vegetative Cover (%)`: Proportional high-contrast blue hexagons (`#0284c7` with light stroke) encoding LiDAR total vegetative cover against the warm temperature base.
  - `Socioeconomic Rings (Poverty %)`: Hollow cyan rings encoding ACS poverty rate at each ZCTA centroid.
  - `Building Coverage (FAR)`: Hollow purple squares encoding MapPLUTO building coverage ratio.
  - `None (Temperature Base Only)`: Displays only the base temperature choropleth.
- **Hover Tooltips**: Hover over any ZCTA polygon or overlay symbol to inspect its neighborhood name, coastal regime, surface temperature, vegetative cover, building coverage, poverty rate, and median income.

### View 2: Normalized Parallel Coordinates Plot
- **Five-Factor Comparison**: Displays all filtered ZCTAs across five Min-Max normalized axes (`[0, 1]`): `Surface Temp (°F)`, `Vegetative Cover (%)`, `Building Coverage (FAR)`, `Poverty Rate (%)`, and `Median Income ($)`.
- **Dynamic Stratification Sync**: Automatically synchronizes its color encoding and bold stratum mean profiles with the stratification mode selected in **View 3** (`Coastal vs. Inland` or `By Borough`).
- **Focal Highlight & Hover**: The selected Focal ZCTA is overlaid as a bold gold polyline, and hovering over any line displays its exact normalized score on each axis.

### View 3: Factor-Switching & Stratified Regression Plot
- **X-Axis Driver Switcher**: Toggle the X-axis among four candidate drivers (`Vegetative Cover (%)`, `Building Coverage (FAR)`, `Poverty Rate (%)`, `Median Income ($)`) against Y-axis `Surface Temp (°F)`.
- **Stratified OLS Fit Switcher**: Toggle between:
  - `Coastal vs. Inland (Is_Coastal)`: Fits separate OLS regression lines for Coastal and Inland ZCTAs to isolate sea-breeze confounding.
  - `By Borough (5 Boroughs)`: Fits independent regression slopes for each of the five NYC boroughs.
  - `Citywide Baseline Only`: Highlights the single citywide OLS regression baseline with a bold high-contrast crimson dashed line.
- **Cooling Residual Diagnosis & Summary Table**: Displays a vertical gold residual line from the selected Focal ZCTA to its stratum regression line, a quantitative diagnostic banner (Observed vs. Expected temperature and residual), and a live summary table of stratum slopes, intercepts, and Pearson $r$ correlations.

---

## 5. Example Usage

### Example 1: Decoupling Coastal Cooling from Inland Heat Exposure
1. Launch the dashboard with `streamlit run app.py`.
2. In **View 3**, keep the X-axis set to `Vegetative Cover (%)` and the stratification mode set to `Coastal vs. Inland (Is_Coastal)`.
3. Observe the two stratified OLS lines and the summary table below: **Inland** ZCTAs average `99.56 °F` (intercept `100.63 °F`) compared to `97.05 °F` for **Coastal** ZCTAs, confirming a `~2.5 °F` coastal sea-breeze cooling offset.
4. In **View 2**, compare the bold cyan (`Coastal`) and orange (`Inland`) mean polylines across all five normalized axes to see how temperature, greenery, building coverage, and poverty co-vary between regimes.

### Example 2: Diagnosing a High-Risk Neighborhood's Cooling Residual
1. In the top control bar, open **3. Focal ZCTA (Coordinated Highlight)** and select `10458 — Bedford Park-Fordham North (Coastal)` (or any neighborhood of interest).
2. **View 1** immediately outlines `10458` in gold on the temperature map; toggle the overlay between `Vegetative Cover (%)` and `Socioeconomic Rings (Poverty %)` to inspect its local greenery (`32.1%`) and poverty burden (`31.3%`) without color mixing.
3. **View 3** highlights `10458` with a gold diamond and draws a vertical gold residual line to its stratum regression baseline, while the diagnostic banner reports its exact observed vs. expected temperature and residual (`°F`).
4. Click **Clear Select** in the top-right corner to reset all filters and return **Focal ZCTA** to `None`.

### Example 3: Brushing High-Poverty Neighborhoods Across All Three Views
1. In the top control bar, set **4. View 2 Axis Brushing Factor** to `Poverty Rate (%)`.
2. Drag the **Brush Range** slider to `25.0 – 45.2` to isolate the 29 highest-poverty ZCTAs in NYC.
3. **View 1** filters the map to highlight where high-poverty neighborhoods cluster spatially (e.g., South Bronx, Central Brooklyn, East Harlem), **View 2** isolates their five-factor profiles, and **View 3** recalculates the OLS regression slopes specifically for this vulnerable cohort.

