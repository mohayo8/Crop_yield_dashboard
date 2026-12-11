"""
Prediction & Explainability Service wrapping the trained CatBoost GPU and LightGBM models.
Computes live yield forecasts, local TreeSHAP attributions, and nitrogen response curves.
"""

from dataclasses import replace
import pickle
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb

from dashboard.domain_models import (
    PlotSimulationRequest,
    YieldPredictionSummary,
    ShapContributionItem,
    NitrogenResponsePoint,
    ArtifactLoadError,
)
from dashboard.biophysical_formulas import build_engineered_plot_features
from dashboard.spatial_repository import SpatialBaselineRepository


FEATURE_COLS_30D = [
    "ph", "soc", "cec", "bdod", "nitrogen",
    "elevation", "plot_slope", "twi",
    "applied_n_kg", "inorganic_fert", "organic_fert",
    "gdd_early", "precip_early", "pet_early", "vpd_early", "srad_early", "sm_early",
    "ndvi_early", "evi_early",
    "gdd_flowering", "precip_flowering", "pet_flowering", "vpd_flowering", "srad_flowering", "sm_flowering",
    "msi_flowering", "ndvi_flowering", "evi_flowering",
    "gdd_grainfill", "precip_grainfill", "pet_grainfill", "vpd_grainfill", "srad_grainfill", "sm_grainfill",
    "msi_grainfill", "ndvi_grainfill", "evi_grainfill",
    "ndvi_delta_vegetative", "ndvi_delta_senescence",
    "crop_type", "agro_ecological_zone", "crop_variety",
]

CATEGORICAL_COLS = ["crop_type", "agro_ecological_zone", "crop_variety"]

HUMAN_LABELS = {
    "ndvi_flowering": "Peak Flowering NDVI (MODIS)",
    "evi_flowering": "Peak Flowering EVI (MODIS)",
    "ndvi_grainfill": "Grain-Fill Canopy NDVI",
    "evi_early": "Early Vegetative EVI",
    "ndvi_early": "Early Vegetative NDVI",
    "sm_flowering": "Flowering Root-Zone Moisture",
    "sm_early": "Early Root-Zone Moisture",
    "sm_grainfill": "Grain-Fill Root-Zone Moisture",
    "msi_flowering": "Flowering Moisture Stress (MSI)",
    "msi_grainfill": "Grain-Fill Moisture Stress (MSI)",
    "nitrogen": "Available Soil + Applied Nitrogen",
    "applied_n_kg": "Applied Fertilizer N (kg/ha)",
    "soc": "Soil Organic Carbon (g/kg)",
    "ph": "Soil pH (0-30cm)",
    "crop_type": "Staple Crop Species",
    "crop_variety": "Seed & Management Regime",
    "agro_ecological_zone": "Agro-Ecological Zone",
    "ndvi_delta_vegetative": "Vegetative Canopy Growth Rate",
    "ndvi_delta_senescence": "Grain-Fill Senescence Rate",
    "precip_flowering": "Flowering Rainfall (mm)",
    "precip_early": "Early Vegetative Rainfall (mm)",
    "gdd_flowering": "Flowering Thermal Time (GDD)",
}


class CropYieldPredictionService:
    """Executes single-plot inference, local TreeSHAP attribution, and sensitivity curves."""

    def __init__(self, base_dir: Path, repository: SpatialBaselineRepository) -> None:
        self._base_dir = base_dir
        self._repo = repository
        self._cb_model = self._load_catboost_model()
        self._lgbm_model = self._load_lightgbm_model()

    def _load_catboost_model(self) -> CatBoostRegressor:
        model_path = self._base_dir / "outputs" / "models" / "catboost_30d_gpu.cbm"
        if not model_path.exists():
            raise ArtifactLoadError(f"CatBoost model missing at {model_path}")
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        return model

    def _load_lightgbm_model(self):
        txt_path = self._base_dir / "outputs" / "models" / "lightgbm_30d.txt"
        if txt_path.exists():
            return lgb.Booster(model_file=str(txt_path))
        pkl_path = self._base_dir / "outputs" / "models" / "lightgbm_30d.pkl"
        if pkl_path.exists():
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
        raise ArtifactLoadError(f"LightGBM model missing at {txt_path} and {pkl_path}")

    def predict_plot_yield(self, request: PlotSimulationRequest) -> YieldPredictionSummary:
        """Runs dual-model inference, local TreeSHAP explanation, and agronomic diagnostics."""
        baseline = self._repo.resolve_nearest_plot_baseline(
            request.location, request.management.crop_type
        )
        feature_row = build_engineered_plot_features(baseline, request)

        cb_pred = self._predict_catboost_single(feature_row)
        lgb_pred = self._predict_lightgbm_single(feature_row)
        ensemble_mean = round((cb_pred + lgb_pred) / 2.0, 3)

        ci_half_width = max(0.28, abs(cb_pred - lgb_pred) + 0.32)
        ci_low = round(max(0.15, cb_pred - ci_half_width), 3)
        ci_high = round(cb_pred + ci_half_width, 3)

        regional_avg = self._repo.get_regional_crop_mean_yield(
            request.location.country, request.management.crop_type
        )
        pct_vs_regional = round(((cb_pred - regional_avg) / max(regional_avg, 0.1)) * 100.0, 1)

        shap_items = self._compute_local_shap_drivers(feature_row)
        risk_label = self._classify_risk_status(feature_row, pct_vs_regional)
        advice = self._build_extension_recommendations(feature_row, request, pct_vs_regional)

        return YieldPredictionSummary(
            catboost_yield_tha=cb_pred,
            lightgbm_yield_tha=lgb_pred,
            ensemble_mean_tha=ensemble_mean,
            confidence_interval_low_tha=ci_low,
            confidence_interval_high_tha=ci_high,
            regional_crop_average_tha=regional_avg,
            yield_vs_regional_pct=pct_vs_regional,
            moisture_stress_flowering=feature_row["msi_flowering"],
            moisture_stress_grainfill=feature_row["msi_grainfill"],
            risk_status_label=risk_label,
            top_shap_drivers=shap_items,
            agronomic_recommendations=advice,
            engineered_feature_row=feature_row,
        )

    def simulate_nitrogen_response(
        self,
        request: PlotSimulationRequest,
    ) -> List[NitrogenResponsePoint]:
        """Simulates crop yield response across nitrogen application rates (0 to 150 kg N/ha)."""
        baseline = self._repo.resolve_nearest_plot_baseline(
            request.location, request.management.crop_type
        )
        n_rates = [0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0]
        points: List[NitrogenResponsePoint] = []
        zero_n_yield = 0.0

        for idx, n_rate in enumerate(n_rates):
            updated_mgmt = replace(
                request.management,
                applied_nitrogen_kg_ha=n_rate,
                use_inorganic_fertilizer=(n_rate > 0.0),
            )
            sim_req = replace(request, management=updated_mgmt)
            row = build_engineered_plot_features(baseline, sim_req)
            pred_y = self._predict_catboost_single(row)
            if idx == 0:
                zero_n_yield = pred_y
                marginal = 0.0
            else:
                marginal = round(((pred_y - zero_n_yield) * 1000.0) / n_rate, 2)
            points.append(
                NitrogenResponsePoint(
                    nitrogen_kg_ha=n_rate,
                    predicted_yield_tha=pred_y,
                    marginal_gain_kg_per_kg_n=marginal,
                )
            )
        return points

    def _predict_catboost_single(self, feature_row: dict) -> float:
        df_row = pd.DataFrame([{col: feature_row[col] for col in FEATURE_COLS_30D}])
        for col in CATEGORICAL_COLS:
            df_row[col] = df_row[col].astype(str)
        pred = float(self._cb_model.predict(df_row)[0])
        return round(float(np.clip(pred, 0.18, 9.50)), 3)

    def _predict_lightgbm_single(self, feature_row: dict) -> float:
        df_row = pd.DataFrame([{col: feature_row[col] for col in FEATURE_COLS_30D}])
        for col in CATEGORICAL_COLS:
            df_row[col] = df_row[col].astype("category")
        pred = float(self._lgbm_model.predict(df_row)[0])
        return round(float(np.clip(pred, 0.18, 9.50)), 3)

    def _compute_local_shap_drivers(self, feature_row: dict, top_k: int = 10) -> List[ShapContributionItem]:
        df_row = pd.DataFrame([{col: feature_row[col] for col in FEATURE_COLS_30D}])
        for col in CATEGORICAL_COLS:
            df_row[col] = df_row[col].astype(str)
        pool = Pool(df_row, cat_features=CATEGORICAL_COLS)
        shap_vec = np.array(self._cb_model.get_feature_importance(pool, type="ShapValues"))[0, :-1]

        ranked_indices = np.argsort(np.abs(shap_vec))[::-1][:top_k]
        items: List[ShapContributionItem] = []
        for idx in ranked_indices:
            fname = FEATURE_COLS_30D[idx]
            raw_val = feature_row[fname]
            val_str = f"{raw_val:.3f}" if isinstance(raw_val, float) else str(raw_val)
            items.append(
                ShapContributionItem(
                    feature_name=fname,
                    display_label=HUMAN_LABELS.get(fname, fname),
                    feature_value=val_str,
                    shap_impact_tha=round(float(shap_vec[idx]), 4),
                )
            )
        return items

    def _classify_risk_status(self, row: dict, pct_vs_regional: float) -> str:
        if row["msi_flowering"] > 28.0 or row["msi_grainfill"] > 35.0:
            return "High Drought / Moisture Stress Alert"
        if pct_vs_regional >= 12.0:
            return "Above-Average Yield Potential"
        if pct_vs_regional <= -15.0:
            return "Below-Average Yield Warning"
        return "Normal / Stable Seasonal Outlook"

    def _build_extension_recommendations(
        self,
        row: dict,
        request: PlotSimulationRequest,
        pct_vs_regional: float,
    ) -> List[str]:
        recs: List[str] = []
        if row["msi_flowering"] > 20.0 or row["msi_grainfill"] > 20.0:
            recs.append(
                f"Moisture Deficit Detected (Flowering MSI = {row['msi_flowering']:.1f} mm, Grain-Fill MSI = {row['msi_grainfill']:.1f} mm): "
                "Recommend tied ridging, mulching, or supplemental micro-irrigation during anthesis to protect pollination."
            )
        if row["ph"] < 5.5:
            recs.append(
                f"Acidic Soil Alert (pH = {row['ph']:.2f}): Apply agricultural lime (1.5–2.0 t/ha) prior to planting to unlock phosphorus and nitrogen uptake efficiency."
            )
        if request.management.applied_nitrogen_kg_ha < 30.0 and request.management.crop_type not in ("Beans_Legumes", "Groundnut_Soybean"):
            recs.append(
                f"Sub-Optimal Nitrogen Input ({request.management.applied_nitrogen_kg_ha:.0f} kg N/ha): Top-dressing 45–60 kg N/ha split between basal and knee-high stages can substantially boost canopy NDVI."
            )
        if request.management.crop_variety == "Traditional_Local":
            recs.append(
                "Cultivar Upgrade Opportunity: Transitioning from Traditional Local seed to certified Improved OPV or Drought-Tolerant Hybrid increases potential canopy greenness and grain conversion."
            )
        if not recs:
            recs.append(
                f"Optimal Biophysical Profile ({pct_vs_regional:+.1f}% vs. regional mean): Maintain current integrated soil fertility and canopy management practices."
            )
        return recs
