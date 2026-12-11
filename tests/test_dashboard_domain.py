"""
Unit tests for the Precision Agriculture Yield Prediction Dashboard domain & services.
Follows Clean Code F.I.R.S.T. principles (Fast, Independent, Repeatable, Self-Validating, Timely).
"""

from pathlib import Path
import numpy as np
import pytest

from dashboard.domain_models import (
    LocationCoordinates,
    CropManagementPlan,
    ClimateScenarioAdjustment,
    PlotSimulationRequest,
    InvalidPlotParameterError,
)
from dashboard.biophysical_formulas import (
    calculate_growing_degree_days,
    calculate_vapor_pressure_deficit,
    calculate_moisture_stress_index,
)
from dashboard.spatial_repository import SpatialBaselineRepository
from dashboard.prediction_service import CropYieldPredictionService


BASE_DIR = Path(__file__).resolve().parent.parent


def test_location_coordinates_validation_rejects_out_of_bounds():
    with pytest.raises(InvalidPlotParameterError):
        LocationCoordinates(country="Ethiopia", latitude=65.0, longitude=38.5, elevation_m=1800.0)


def test_crop_management_plan_rejects_negative_nitrogen():
    with pytest.raises(InvalidPlotParameterError):
        CropManagementPlan(
            crop_type="Maize",
            crop_variety="Improved_Hybrid",
            agro_ecological_zone="Highland",
            applied_nitrogen_kg_ha=-10.0,
            use_inorganic_fertilizer=True,
            use_organic_fertilizer=False,
        )


def test_growing_degree_days_equation_3_1():
    gdd = calculate_growing_degree_days(tmax_c=30.0, tmin_c=18.0, window_days=35, base_temp_c=10.0)
    assert np.isclose(gdd, 490.0, atol=1e-3)


def test_vapor_pressure_deficit_equation_3_4():
    vpd = calculate_vapor_pressure_deficit(mean_temp_c=25.0, dew_temp_c=16.0)
    assert 1.2 < vpd < 1.5


def test_moisture_stress_index_equation_3_5_flags_drought_only():
    drought_msi = calculate_moisture_stress_index(rainfall_mm=45.0, pet_mm=150.0, critical_ratio=0.65)
    adequate_msi = calculate_moisture_stress_index(rainfall_mm=130.0, pet_mm=150.0, critical_ratio=0.65)
    assert drought_msi > 50.0
    assert adequate_msi == 0.0


def test_spatial_repository_resolves_environmental_baseline():
    repo = SpatialBaselineRepository(BASE_DIR)
    coords = LocationCoordinates(country="Ethiopia", latitude=9.15, longitude=38.75, elevation_m=2100.0)
    baseline = repo.resolve_nearest_plot_baseline(coords, crop_type="Maize")
    assert 4.0 <= baseline["ph"] <= 8.5
    assert 0.15 <= baseline["ndvi_flowering"] <= 0.92


def test_prediction_service_forecasts_and_explains_yield():
    repo = SpatialBaselineRepository(BASE_DIR)
    service = CropYieldPredictionService(BASE_DIR, repo)
    request = PlotSimulationRequest(
        location=LocationCoordinates(country="Kenya", latitude=-0.42, longitude=36.95, elevation_m=1650.0),
        management=CropManagementPlan(
            crop_type="Maize",
            crop_variety="Improved_Hybrid",
            agro_ecological_zone="Highland",
            applied_nitrogen_kg_ha=60.0,
            use_inorganic_fertilizer=True,
            use_organic_fertilizer=True,
        ),
        climate_scenario=ClimateScenarioAdjustment(
            rainfall_change_pct=0.0,
            temperature_delta_c=0.0,
            canopy_ndvi_adjustment=0.0,
        ),
    )
    forecast = service.predict_plot_yield(request)
    assert 0.2 <= forecast.catboost_yield_tha <= 9.5
    assert 0.2 <= forecast.lightgbm_yield_tha <= 9.5
    assert forecast.confidence_interval_low_tha < forecast.catboost_yield_tha < forecast.confidence_interval_high_tha
    assert len(forecast.top_shap_drivers) >= 5

    n_curve = service.simulate_nitrogen_response(request)
    assert len(n_curve) >= 7
    assert n_curve[-1].predicted_yield_tha >= n_curve[0].predicted_yield_tha


def test_chart_builders_produce_valid_plotly_figures():
    from dashboard.chart_builders import (
        build_local_shap_chart,
        build_nitrogen_response_chart,
        build_geospatial_yield_map,
        build_lead_time_progression_chart,
        build_subgroup_equity_chart,
    )

    repo = SpatialBaselineRepository(BASE_DIR)
    service = CropYieldPredictionService(BASE_DIR, repo)
    request = PlotSimulationRequest(
        location=LocationCoordinates(country="Ethiopia", latitude=9.0, longitude=38.7, elevation_m=2100.0),
        management=CropManagementPlan(
            crop_type="Wheat",
            crop_variety="Improved_Hybrid",
            agro_ecological_zone="Highland",
            applied_nitrogen_kg_ha=45.0,
            use_inorganic_fertilizer=True,
            use_organic_fertilizer=False,
        ),
        climate_scenario=ClimateScenarioAdjustment(),
    )
    forecast = service.predict_plot_yield(request)
    n_curve = service.simulate_nitrogen_response(request)

    shap_fig = build_local_shap_chart(forecast.top_shap_drivers)
    n_fig = build_nitrogen_response_chart(n_curve, 45.0, forecast.catboost_yield_tha)
    lt_fig = build_lead_time_progression_chart(repo.report["lead_time_benchmark"])
    sample_map_df = repo.sample_geospatial_plots(["Maize", "Wheat"], ["Ethiopia", "Kenya"], max_points=200)
    map_fig_num = build_geospatial_yield_map(sample_map_df, color_col="yield_tha")
    map_fig_cat = build_geospatial_yield_map(sample_map_df, color_col="crop_type")
    eq_fig = build_subgroup_equity_chart(repo.report["subgroup_equity"]["by_crop"], "8-Crop Equity")

    assert len(shap_fig.data) == 1
    assert len(n_fig.data) == 2
    assert len(lt_fig.data) == 2
    assert len(map_fig_num.data) >= 1
    assert len(map_fig_cat.data) >= 1
    assert len(eq_fig.data) == 2


def test_streamlit_app_all_tabs_render_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "dashboard_app.py"), default_timeout=60).run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"
