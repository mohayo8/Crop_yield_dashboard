# Multi-Source Sub-Saharan African Crop Yield Prediction Model & Decision-Support Dashboard (50,000 Plots, 8 Staple Crops, GPU)

**Author**: Mohamed Abdulaziz Mohamed (Student ID: 670006)  
**Project**: DSA 3900 - Applied Data Science Project  
**Supervisor**: Dr. Gabriel Otieno  
**Topic**: Predictive Modeling and Machine Learning for Crop Yield Optimization in Precision Agriculture  
**Hardware Acceleration**: NVIDIA GeForce RTX 5060 Laptop GPU (`task_type="GPU"`, CUDA Tree Learner & Native GPU TreeSHAP)  
**Live Dashboard**: [https://cropyielddashboard-ix9koo4b6czenlmec7wmqr.streamlit.app/](https://cropyielddashboard-ix9koo4b6czenlmec7wmqr.streamlit.app/)

---

## Overview

This repository contains the complete multi-source empirical machine learning pipeline organized into **7 self-contained, pre-executed stage-by-stage Jupyter Notebooks (`.ipynb`)** and a **Clean Code Interactive Farmer & Extension Decision-Support Dashboard (`dashboard_app.py`)** predicting smallholder and field-trial crop yields across **50,000 real GPS-referenced plots** spanning **8 major staple crops** (**Maize, Beans/Legumes, Rice, Sorghum, Millet, Groundnut/Soybean, Wheat, and Barley**) in **15 Sub-Saharan African countries** (`2008–2021`).

---

## Launching the Live Interactive Dashboard

### Cloud Deployment (Live)
Open the deployed dashboard directly on Streamlit Community Cloud:
- **Live URL:** [https://cropyielddashboard-ix9koo4b6czenlmec7wmqr.streamlit.app/](https://cropyielddashboard-ix9koo4b6czenlmec7wmqr.streamlit.app/)

### Running Locally
Double-click **[run_dashboard.bat](run_dashboard.bat)** or run:
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard_app.py --server.port 8501
```
Then open **`http://localhost:8501`** in your browser.

### How a Farmer or Extension Officer Uses the Dashboard
Instead of typing 40 satellite/climate variables manually, the user provides **only 3 simple inputs** in the sidebar:
1. **Location (`Country` + `GPS Coordinates` / `Elevation`)**: Automatically resolves the local `ISRIC SoilGrids v2.0 (0–30 cm)` soil profile, `ECMWF ERA5` seasonal climate baseline, and `NASA MODIS MOD13Q1` canopy reflectance baseline via spatial `cKDTree` Inverse-Distance Weighting over the 50,000 real plots.
2. **Crop & Cultivar (`8` Staple Crops + `3` Seed Regimes)**: Selects `Maize`, `Beans_Legumes`, `Rice`, `Sorghum`, `Millet`, `Groundnut_Soybean`, `Wheat`, or `Barley`, and `Improved_Hybrid`, `Improved_OPV`, or `Traditional_Local`.
3. **Agronomic Management & Seasonal Scenario**: Adjusts `Applied Nitrogen Fertilizer (0–150 kg N/ha)`, `Inorganic/Organic Fertilizer`, and optional `Rainfall/Temperature Anomaly` or `Lab Soil pH/N Overrides`.

The dashboard immediately returns:
- **Dual-Model Yield Forecast (`CatBoost RTX 5060 GPU` + `LightGBM`)** with **95% Prediction Interval** and regional comparison.
- **Plot-Level `TreeSHAP` Attribution Chart** explaining the exact positive/negative drivers for that specific field.
- **Simulated Nitrogen Fertilizer Response Curve (`0–150 kg N/ha`)** quantifying marginal grain gain per $\text{kg N}$.
- **Automated Agronomic Extension Advisory** (drought mitigation, soil liming, cultivar upgrade, and split N top-dressing recommendations).

---

## Stage-by-Stage Jupyter Notebooks (`.ipynb`)

1. **`01_Data_Acquisition_and_Harmonization.ipynb` (Stage 1 — Sections 3.4 & 3.5.1)**
2. **`02_Phenological_Feature_Engineering.ipynb` (Stage 2 — Section 3.5.2, Equations 3.1–3.5)**
3. **`03_Model_Training_and_Benchmarking.ipynb` (Stage 3 — Sections 3.5.3 & 3.7, Tables 3.3 & 3.4)**
4. **`04_Evaluation_LeadTime_and_Subgroup_Equity.ipynb` (Stage 4 — Sections 3.5.4 & 3.8, Equations 3.6–3.8)**
5. **`05_SHAP_Interpretability_and_PDP.ipynb` (Stage 5 — Sections 3.5.4 & 3.6, Equation 3.9)**
6. **`06_Presentation_and_Poster_Generators.ipynb` (Stage 6 — Academic Deliverables)**
7. **`07_Interactive_Dashboard_and_Decision_Support.ipynb` (Stage 7 — Clean Code Dashboard & F.I.R.S.T. Unit Test Verification)**
8. **`pilot/00_Synthetic_Pilot_Feasibility.ipynb` (Archived Stage 0)**
