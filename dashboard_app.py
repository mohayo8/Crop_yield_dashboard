"""
Precision Agriculture Crop Yield Prediction & Extension Decision-Support Dashboard.
Author: Mohamed Abdulaziz Mohamed (Student ID: 670006)
Supervisor: Dr. Gabriel Otieno | Course: DSA 3900
Styled with a cohesive Agricultural Canopy, Harvest Gold & Loam Soil theme.
"""

import importlib
from pathlib import Path
import pandas as pd
import streamlit as st

import dashboard.chart_builders as _cb_mod
importlib.reload(_cb_mod)

from dashboard.domain_models import (
    SUPPORTED_CROPS,
    AGRO_ECOLOGICAL_ZONES,
    SEED_VARIETIES,
    LocationCoordinates,
    CropManagementPlan,
    ClimateScenarioAdjustment,
    PlotSimulationRequest,
    YieldPredictionSummary,
)
from dashboard.spatial_repository import SpatialBaselineRepository
from dashboard.prediction_service import CropYieldPredictionService
from dashboard.chart_builders import (
    build_local_shap_chart,
    build_nitrogen_response_chart,
    build_geospatial_yield_map,
    build_lead_time_progression_chart,
    build_subgroup_equity_chart,
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_dashboard_services():
    repository = SpatialBaselineRepository(BASE_DIR)
    prediction_service = CropYieldPredictionService(BASE_DIR, repository)
    return repository, prediction_service


def configure_page_theme() -> None:
    st.set_page_config(
        page_title="SSA 8-Crop Yield Prediction Dashboard | Mohamed-670006",
        page_icon="🌾",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        /* Warm Harvest Parchment Main Canvas & Sage Sidebar */
        .stApp {
            background-color: #F7F9F4;
            color: #1C2E21;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E8F0E4 0%, #DDE9D7 100%);
            border-right: 2px solid #C5D8BC;
        }
        [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            color: #12372A !important;
        }

        /* Agricultural Canopy Header Banner with Golden Harvest Accent */
        .main-banner {
            background: linear-gradient(135deg, #12372A 0%, #1B5E20 55%, #2E7D32 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.75rem;
            border-radius: 12px;
            border-bottom: 5px solid #D4A338;
            box-shadow: 0 4px 14px rgba(18, 55, 42, 0.16);
            margin-bottom: 1.2rem;
        }
        .main-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.65rem;
            font-weight: 800;
            margin: 0 0 0.3rem 0;
        }
        .main-banner p {
            color: #E8F5E9;
            font-size: 0.95rem;
            margin: 0;
        }
        .harvest-badge {
            background-color: #D4A338;
            color: #12372A;
            padding: 0.18rem 0.6rem;
            border-radius: 6px;
            font-weight: 700;
            font-size: 0.82rem;
            margin-left: 0.4rem;
        }

        /* Elevated Field Metric Cards */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #CBE0C3;
            border-left: 5px solid #2E7D32;
            border-radius: 10px;
            padding: 0.75rem 0.85rem;
            box-shadow: 0 2px 6px rgba(27, 94, 32, 0.07);
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p {
            color: #3B5240 !important;
            font-weight: 700 !important;
            font-size: 0.84rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            color: #12372A !important;
            font-weight: 800 !important;
            font-size: 1.45rem !important;
            line-height: 1.25 !important;
            white-space: nowrap !important;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.78rem !important;
        }

        /* Botanical Pill Navigation Tabs */
        button[data-baseweb="tab"] {
            background-color: #E6EFE2 !important;
            color: #12372A !important;
            border-radius: 8px 8px 0 0 !important;
            margin-right: 6px !important;
            padding: 0.55rem 1.15rem !important;
            font-weight: 700 !important;
            border: 1px solid #C5D8BC !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #1B5E20 !important;
            color: #FFFFFF !important;
            border-bottom: 4px solid #D4A338 !important;
        }

        /* Custom Agronomic Extension Advisory Cards */
        .agri-advisory-card {
            background-color: #EFF6EC;
            border: 1px solid #C5DEC0;
            border-left: 5px solid #2E7D32;
            color: #1A3322;
            padding: 0.85rem 1.1rem;
            border-radius: 8px;
            margin-bottom: 0.65rem;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .agri-advisory-warning {
            background-color: #FDF6E7;
            border: 1px solid #EED69F;
            border-left: 5px solid #C86428;
            color: #4A2C11;
            padding: 0.85rem 1.1rem;
            border-radius: 8px;
            margin-bottom: 0.65rem;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_banner() -> None:
    st.markdown(
        """
        <div class="main-banner">
            <h1>🌾 Sub-Saharan Africa Multi-Crop Yield Prediction & Precision Extension System</h1>
            <p><b>DSA 3900 Applied Data Science Project (Proposal Mohamed-670006)</b> &nbsp;•&nbsp;
            Researcher: <b>Mohamed Abdulaziz Mohamed (ID: 670006)</b> &nbsp;•&nbsp;
            Supervisor: <b>Dr. Gabriel Otieno</b>
            <span class="harvest-badge">50,000 Real Plots • 8 Staple Crops • RTX 5060 GPU</span></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_simulation_request_from_sidebar(
    presets: dict,
) -> PlotSimulationRequest:
    st.sidebar.header("🚜 Farmer & Extension Inputs")
    st.sidebar.caption("Select field location, crop, and management. SoilGrids, ERA5 & MODIS baselines auto-resolve via GPS.")

    country_list = list(presets.keys())
    selected_country = st.sidebar.selectbox("1. Country (15 SSA Nations)", country_list, index=0)
    country_info = presets[selected_country]

    col_lat, col_lon = st.sidebar.columns(2)
    latitude = col_lat.number_input("Latitude (°)", min_value=-35.0, max_value=18.0, value=float(country_info["latitude"]), step=0.1)
    longitude = col_lon.number_input("Longitude (°)", min_value=-18.0, max_value=50.0, value=float(country_info["longitude"]), step=0.1)
    elevation_m = st.sidebar.slider("Elevation (m a.s.l.)", min_value=0, max_value=3800, value=int(country_info["elevation_m"]), step=25)

    st.sidebar.subheader("🌱 Crop & Agronomic Plan")
    crop_type = st.sidebar.selectbox("2. Staple Crop Species", list(SUPPORTED_CROPS), index=0)
    default_aez_idx = list(AGRO_ECOLOGICAL_ZONES).index(country_info["default_aez"]) if country_info["default_aez"] in AGRO_ECOLOGICAL_ZONES else 0
    aez = st.sidebar.selectbox("3. Agro-Ecological Zone", list(AGRO_ECOLOGICAL_ZONES), index=default_aez_idx)
    variety = st.sidebar.selectbox("4. Seed & Cultivar Regime", list(SEED_VARIETIES), index=0)

    applied_n = st.sidebar.slider("Applied Nitrogen Fertilizer (kg N/ha)", min_value=0.0, max_value=150.0, value=45.0, step=5.0)
    col_f1, col_f2 = st.sidebar.columns(2)
    use_inorg = col_f1.checkbox("Inorganic Fert.", value=(applied_n > 0))
    use_org = col_f2.checkbox("Organic Manure", value=False)

    with st.sidebar.expander("🌦️ Seasonal Climate & Soil Overrides (Optional)", expanded=False):
        rain_pct = st.slider("Seasonal Rainfall Anomaly (%)", min_value=-50.0, max_value=50.0, value=0.0, step=5.0)
        temp_delta = st.slider("Temperature Anomaly (°C)", min_value=-2.0, max_value=3.5, value=0.0, step=0.5)
        ndvi_adj = st.slider("Canopy NDVI Adjustment", min_value=-0.15, max_value=0.15, value=0.0, step=0.01)
        override_soil = st.checkbox("Override Soil pH / Nitrogen from Lab Test", value=False)
        soil_ph_val = st.slider("Lab Soil pH (0-30cm)", 4.5, 8.2, 6.2, 0.1) if override_soil else -1.0
        soil_n_val = st.slider("Lab Soil Nitrogen (g/kg)", 0.4, 5.0, 1.5, 0.1) if override_soil else -1.0

    return PlotSimulationRequest(
        location=LocationCoordinates(
            country=selected_country,
            latitude=latitude,
            longitude=longitude,
            elevation_m=float(elevation_m),
        ),
        management=CropManagementPlan(
            crop_type=crop_type,
            crop_variety=variety,
            agro_ecological_zone=aez,
            applied_nitrogen_kg_ha=applied_n,
            use_inorganic_fertilizer=use_inorg,
            use_organic_fertilizer=use_org,
        ),
        climate_scenario=ClimateScenarioAdjustment(
            rainfall_change_pct=rain_pct,
            temperature_delta_c=temp_delta,
            canopy_ndvi_adjustment=ndvi_adj,
            soil_ph_override=soil_ph_val,
            soil_nitrogen_override=soil_n_val,
        ),
    )


def render_simulator_tab(
    service: CropYieldPredictionService,
    request: PlotSimulationRequest,
) -> None:
    forecast = service.predict_plot_yield(request)
    n_curve = service.simulate_nitrogen_response(request)

    render_kpi_metrics_row(forecast, request)
    st.markdown("<hr style='border: 1px solid #CBE0C3; margin: 0.9rem 0;'>", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_local_shap_chart(forecast.top_shap_drivers), width="stretch")
    with col_right:
        st.plotly_chart(
            build_nitrogen_response_chart(
                n_curve,
                request.management.applied_nitrogen_kg_ha,
                forecast.catboost_yield_tha,
            ),
            width="stretch",
        )

    render_recommendations_and_environment(forecast)


def _format_msi_delta(max_msi: float) -> tuple[str, str]:
    if max_msi <= 0.0:
        return "✓ No Drought Stress", "off"
    if max_msi <= 20.0:
        return f"Mild Deficit ({max_msi:.1f} mm)", "off"
    return f"+{max_msi:.1f} mm Drought Stress", "inverse"


def _format_risk_summary(label: str) -> tuple[str, str]:
    if "Drought" in label:
        return "Drought Alert", "inverse"
    if "Above-Average" in label:
        return "Above Avg", "normal"
    if "Below-Average" in label:
        return "Below Avg", "inverse"
    return "Stable", "off"


def render_kpi_metrics_row(
    forecast: YieldPredictionSummary,
    request: PlotSimulationRequest,
) -> None:
    max_msi = max(forecast.moisture_stress_flowering, forecast.moisture_stress_grainfill)
    msi_delta, msi_delta_color = _format_msi_delta(max_msi)
    risk_headline, risk_delta_color = _format_risk_summary(forecast.risk_status_label)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "🌿 CatBoost Forecast",
        f"{forecast.catboost_yield_tha:.2f} t/ha",
        f"{forecast.yield_vs_regional_pct:+.1f}% vs {request.location.country}",
    )
    c2.metric(
        "🌾 LightGBM Forecast",
        f"{forecast.lightgbm_yield_tha:.2f} t/ha",
        f"Ensemble: {forecast.ensemble_mean_tha:.2f} t/ha",
        delta_color="off",
    )
    c3.metric(
        "📏 95% Yield Interval",
        f"{forecast.confidence_interval_low_tha:.2f}–{forecast.confidence_interval_high_tha:.2f} t/ha",
        "Empirical Bootstrap CI",
        delta_color="off",
    )
    c4.metric(
        "💧 Moisture Stress (MSI)",
        f"{forecast.moisture_stress_flowering:.1f} / {forecast.moisture_stress_grainfill:.1f} mm",
        msi_delta,
        delta_color=msi_delta_color,
        help="Flowering / Grain-Fill Moisture Stress Index (Eq. 3.5). 0.0 mm means rainfall meets crop water demand (no drought stress).",
    )
    c5.metric(
        "🌤️ Seasonal Outlook",
        risk_headline,
        forecast.risk_status_label,
        delta_color=risk_delta_color,
    )


def render_recommendations_and_environment(
    forecast: YieldPredictionSummary,
) -> None:
    col_adv, col_env = st.columns([1.15, 1.0])
    with col_adv:
        st.subheader("📋 Automated Agronomic Extension Advisory")
        for rec in forecast.agronomic_recommendations:
            is_alert = any(k in rec for k in ("Deficit", "Acidic", "Sub-Optimal", "Upgrade"))
            css_class = "agri-advisory-warning" if is_alert else "agri-advisory-card"
            icon = "🌾" if not is_alert else "⚠️"
            st.markdown(f"<div class='{css_class}'><b>{icon} Extension Guidance:</b> {rec}</div>", unsafe_allow_html=True)
    with col_env:
        st.subheader("🛰️ Auto-Resolved Multi-Source Plot Profile (40 Predictors)")
        row = forecast.engineered_feature_row
        env_table = pd.DataFrame(
            [
                {"Biophysical Layer": "🌱 ISRIC SoilGrids (0–30cm)", "Resolved Field Indicators": f"pH={row['ph']:.2f}, SOC={row['soc']:.1f} g/kg, CEC={row['cec']:.1f}, N={row['nitrogen']:.2f} g/kg"},
                {"Biophysical Layer": "🛰️ MODIS MOD13Q1 Canopy", "Resolved Field Indicators": f"NDVI Early={row['ndvi_early']:.3f}, Flowering={row['ndvi_flowering']:.3f}, Grain-Fill={row['ndvi_grainfill']:.3f}"},
                {"Biophysical Layer": "☀️ ERA5 Thermal & VPD", "Resolved Field Indicators": f"Flowering GDD={row['gdd_flowering']:.0f} °C-d, VPD={row['vpd_flowering']:.2f} kPa"},
                {"Biophysical Layer": "🌧️ ERA5 Water Balance", "Resolved Field Indicators": f"Flowering Rain={row['precip_flowering']:.0f} mm, Root Moisture={row['sm_flowering']:.3f} m³/m³"},
            ]
        )
        st.dataframe(env_table, width="stretch", hide_index=True)


def render_geospatial_explorer_tab(repo: SpatialBaselineRepository) -> None:
    st.subheader("🗺️ Interactive 50,000-Plot Sub-Saharan African Yield Atlas")
    col_f1, col_f2, col_f3 = st.columns(3)
    selected_crops = col_f1.multiselect("Filter by Staple Crop", list(SUPPORTED_CROPS), default=list(SUPPORTED_CROPS))
    all_countries = list(repo.get_country_presets().keys())
    selected_countries = col_f2.multiselect("Filter by SSA Country", all_countries, default=all_countries[:6])
    color_metric = col_f3.selectbox("Color Map Points By", ["yield_tha", "crop_type", "agro_ecological_zone", "crop_variety"], index=0)

    sample_df = repo.sample_geospatial_plots(selected_crops, selected_countries, max_points=3500)
    st.plotly_chart(build_geospatial_yield_map(sample_df, color_col=color_metric), width="stretch")


def render_benchmark_and_leadtime_tab(repo: SpatialBaselineRepository) -> None:
    report = repo.report
    st.subheader("🏆 Out-of-Season Model Benchmark (Held-Out Survey Waves 2018–2021, n = 8,612 Plots)")

    perf_rows = []
    for model_name, m in report["model_performance_30d"].items():
        perf_rows.append(
            {
                "Model Architecture": model_name,
                "Test RMSE (t/ha) [95% CI]": f"{m['rmse']:.3f} [{m['rmse_ci'][0]:.3f}, {m['rmse_ci'][1]:.3f}]",
                "Test MAE (t/ha) [95% CI]": f"{m['mae']:.3f} [{m['mae_ci'][0]:.3f}, {m['mae_ci'][1]:.3f}]",
                "Test R² [95% CI]": f"{m['r2']:.3f} [{m['r2_ci'][0]:.3f}, {m['r2_ci'][1]:.3f}]",
            }
        )
    st.dataframe(pd.DataFrame(perf_rows), width="stretch", hide_index=True)

    st.plotly_chart(build_lead_time_progression_chart(report["lead_time_benchmark"]), width="stretch")

    fig_dir = BASE_DIR / "outputs" / "figures"
    c1, c2 = st.columns(2)
    if (fig_dir / "actual_vs_predicted.png").exists():
        c1.image(str(fig_dir / "actual_vs_predicted.png"), caption="8-Crop Actual vs. Predicted Yield (2018–2021 Held-Out Test Waves)")
    if (fig_dir / "scaling_progression_comparison.png").exists():
        c2.image(str(fig_dir / "scaling_progression_comparison.png"), caption="Empirical Scaling Progression (3.3k → 15k → 50k → 200k+ Plots)")


def render_explainability_and_equity_tab(repo: SpatialBaselineRepository) -> None:
    report = repo.report
    st.subheader("🔍 Global TreeSHAP Interpretability, Partial Dependence & Subgroup Fairness Audit")

    eq = report["subgroup_equity"]
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_subgroup_equity_chart(eq["by_crop"], "🌿 Out-of-Season Error Across 8 Staple Crops"), width="stretch")
    with c2:
        st.plotly_chart(build_subgroup_equity_chart(eq["by_aez"], "🌍 Out-of-Season Error Across Agro-Ecological Zones"), width="stretch")

    fig_dir = BASE_DIR / "outputs" / "figures"
    g1, g2 = st.columns(2)
    if (fig_dir / "shap_summary_catboost.png").exists():
        g1.image(str(fig_dir / "shap_summary_catboost.png"), caption="Global TreeSHAP Summary — CatBoost RTX 5060 GPU")
    if (fig_dir / "partial_dependence_plots.png").exists():
        g2.image(str(fig_dir / "partial_dependence_plots.png"), caption="4-Panel Partial Dependence Plots (PDP) Across Primary Biophysical Drivers")


def main() -> None:
    configure_page_theme()
    render_top_banner()
    repo, prediction_service = load_dashboard_services()
    presets = repo.get_country_presets()
    simulation_request = build_simulation_request_from_sidebar(presets)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🚜 1. Live Farmer & Extension Simulator",
            "🗺️ 2. 50,000-Plot Geospatial Explorer",
            "📈 3. Model Benchmark & Lead-Time Progression",
            "⚖️ 4. Global SHAP, PDP & Subgroup Equity",
        ]
    )

    with tab1:
        render_simulator_tab(prediction_service, simulation_request)
    with tab2:
        render_geospatial_explorer_tab(repo)
    with tab3:
        render_benchmark_and_leadtime_tab(repo)
    with tab4:
        render_explainability_and_equity_tab(repo)


if __name__ == "__main__":
    main()
