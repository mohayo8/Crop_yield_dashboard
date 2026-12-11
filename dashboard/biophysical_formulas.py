"""
Pure biophysical equations implementing Chapter 3 (Equations 3.1 - 3.5).
Each function performs one mathematical transformation with zero side effects.
"""

import numpy as np
from dashboard.domain_models import PlotSimulationRequest


def calculate_growing_degree_days(
    tmax_c: float,
    tmin_c: float,
    window_days: int,
    base_temp_c: float = 10.0,
) -> float:
    """Equation 3.1: Growing Degree Days over a phenological window."""
    mean_daily_temp = (tmax_c + tmin_c) / 2.0
    daily_thermal_units = max(mean_daily_temp - base_temp_c, 0.0)
    return round(float(daily_thermal_units * window_days), 2)


def calculate_saturation_vapor_pressure(temperature_c: float) -> float:
    """Tetens equation for saturation vapour pressure (kPa)."""
    exponent = (17.27 * temperature_c) / (temperature_c + 237.3)
    return float(0.61078 * np.exp(exponent))


def calculate_vapor_pressure_deficit(mean_temp_c: float, dew_temp_c: float) -> float:
    """Equation 3.4: Vapour Pressure Deficit (kPa)."""
    saturation_pressure = calculate_saturation_vapor_pressure(mean_temp_c)
    actual_vapor_pressure = calculate_saturation_vapor_pressure(dew_temp_c)
    return round(max(saturation_pressure - actual_vapor_pressure, 0.0), 3)


def calculate_moisture_stress_index(
    rainfall_mm: float,
    pet_mm: float,
    critical_ratio: float = 0.60,
) -> float:
    """Equation 3.5: Non-linear Moisture Stress Interaction (MSI)."""
    safe_pet = max(pet_mm, 1e-5)
    moisture_ratio = rainfall_mm / safe_pet
    if moisture_ratio >= critical_ratio:
        return 0.0
    water_deficit = max(pet_mm - rainfall_mm, 0.0)
    stress_severity = max(0.0, 1.0 - (moisture_ratio / critical_ratio))
    return round(float(water_deficit * stress_severity), 3)


def build_engineered_plot_features(
    baseline_row: dict,
    request: PlotSimulationRequest,
) -> dict:
    """Applies farmer management and climate adjustments and recomputes Equations 3.1-3.5."""
    row = dict(baseline_row)
    _apply_management_inputs(row, request)
    _apply_climate_and_soil_adjustments(row, request)
    _recompute_phenological_indices(row)
    return row


def _apply_management_inputs(row: dict, request: PlotSimulationRequest) -> None:
    mgmt = request.management
    row["crop_type"] = mgmt.crop_type
    row["crop_variety"] = mgmt.crop_variety
    row["agro_ecological_zone"] = mgmt.agro_ecological_zone
    row["country"] = request.location.country
    row["elevation"] = round(float(request.location.elevation_m), 1)
    row["applied_n_kg"] = round(float(mgmt.applied_nitrogen_kg_ha), 2)
    row["inorganic_fert"] = int(mgmt.use_inorganic_fertilizer)
    row["organic_fert"] = int(mgmt.use_organic_fertilizer)


def _apply_climate_and_soil_adjustments(row: dict, request: PlotSimulationRequest) -> None:
    scen = request.climate_scenario
    rain_factor = max(0.20, 1.0 + (scen.rainfall_change_pct / 100.0))
    temp_delta = scen.temperature_delta_c

    for stage in ("early", "flowering", "grainfill"):
        row[f"rain_{stage}"] = round(float(row[f"rain_{stage}"] * rain_factor), 2)
        row[f"precip_{stage}"] = row[f"rain_{stage}"]
        row[f"tmax_{stage}"] = round(float(row[f"tmax_{stage}"] + temp_delta), 2)
        row[f"tmin_{stage}"] = round(float(row[f"tmin_{stage}"] + temp_delta), 2)
        row[f"sm_{stage}"] = round(float(np.clip(row[f"sm_{stage}"] * (rain_factor ** 0.55), 0.07, 0.48)), 3)

    if scen.soil_ph_override > 0:
        row["ph"] = round(float(scen.soil_ph_override), 2)

    base_n = scen.soil_nitrogen_override if scen.soil_nitrogen_override > 0 else float(row["nitrogen"])
    n_boost = 0.015 * np.log1p(request.management.applied_nitrogen_kg_ha)
    org_boost = 0.14 if request.management.use_organic_fertilizer else 0.0
    row["nitrogen"] = round(float(np.clip(base_n + n_boost + org_boost, 0.35, 5.50)), 2)

    _update_canopy_reflectance_from_management(row, request, rain_factor)


def _update_canopy_reflectance_from_management(
    row: dict,
    request: PlotSimulationRequest,
    rain_factor: float,
) -> None:
    mgmt = request.management
    variety_bonus = 0.045 if mgmt.crop_variety == "Improved_Hybrid" else (0.022 if mgmt.crop_variety == "Improved_OPV" else 0.0)
    fert_bonus = 0.055 * (np.log1p(mgmt.applied_nitrogen_kg_ha) / np.log1p(120.0)) + (0.018 if mgmt.use_organic_fertilizer else 0.0)
    water_effect = 0.065 * (rain_factor - 1.0)
    total_shift = variety_bonus + fert_bonus + water_effect + request.climate_scenario.canopy_ndvi_adjustment

    row["ndvi_early"] = round(float(np.clip(row["ndvi_early"] + 0.55 * total_shift, 0.14, 0.78)), 3)
    row["ndvi_flowering"] = round(float(np.clip(row["ndvi_flowering"] + total_shift, 0.22, 0.90)), 3)
    row["ndvi_grainfill"] = round(float(np.clip(row["ndvi_grainfill"] + 0.80 * total_shift, 0.17, 0.85)), 3)
    row["evi_early"] = round(float(np.clip(row["evi_early"] + 0.45 * total_shift, 0.10, 0.65)), 3)
    row["evi_flowering"] = round(float(np.clip(row["evi_flowering"] + 0.82 * total_shift, 0.17, 0.82)), 3)
    row["evi_grainfill"] = round(float(np.clip(row["evi_grainfill"] + 0.68 * total_shift, 0.11, 0.75)), 3)


def _recompute_phenological_indices(row: dict) -> None:
    row["gdd_early"] = calculate_growing_degree_days(row["tmax_early"], row["tmin_early"], 40)
    row["gdd_flowering"] = calculate_growing_degree_days(row["tmax_flowering"], row["tmin_flowering"], 35)
    row["gdd_grainfill"] = calculate_growing_degree_days(row["tmax_grainfill"], row["tmin_grainfill"], 30)

    for stage in ("early", "flowering", "grainfill"):
        t_mean = (row[f"tmax_{stage}"] + row[f"tmin_{stage}"]) / 2.0
        row[f"vpd_{stage}"] = calculate_vapor_pressure_deficit(t_mean, row[f"tdew_{stage}"])

    row["msi_flowering"] = calculate_moisture_stress_index(row["rain_flowering"], row["pet_flowering"], 0.65)
    row["msi_grainfill"] = calculate_moisture_stress_index(row["rain_grainfill"], row["pet_grainfill"], 0.60)
    row["ndvi_delta_vegetative"] = round(float(row["ndvi_flowering"] - row["ndvi_early"]), 3)
    row["ndvi_delta_senescence"] = round(float(row["ndvi_flowering"] - row["ndvi_grainfill"]), 3)
