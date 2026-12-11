"""
Immutable Data Transfer Objects (DTOs) and Domain Exceptions for the Crop Yield Dashboard.
Adheres to Clean Code Chapter 5 (Objects and Data Structures) and Chapter 6 (Error Handling).
"""

from dataclasses import dataclass
from typing import List


class InvalidPlotParameterError(ValueError):
    """Raised when a farmer or extension input violates biophysical bounds."""


class ArtifactLoadError(FileNotFoundError):
    """Raised when a required model or dataset file is missing on disk."""


SUPPORTED_CROPS = (
    "Maize",
    "Beans_Legumes",
    "Rice",
    "Sorghum",
    "Millet",
    "Groundnut_Soybean",
    "Wheat",
    "Barley",
)

AGRO_ECOLOGICAL_ZONES = ("Highland", "Sub-Humid", "Semi-Arid", "Humid")
SEED_VARIETIES = ("Improved_Hybrid", "Improved_OPV", "Traditional_Local")


@dataclass(frozen=True)
class LocationCoordinates:
    country: str
    latitude: float
    longitude: float
    elevation_m: float

    def __post_init__(self) -> None:
        if not (-36.0 <= self.latitude <= 20.0):
            raise InvalidPlotParameterError(f"Latitude {self.latitude} is outside Sub-Saharan Africa bounds [-36, 20].")
        if not (-20.0 <= self.longitude <= 52.0):
            raise InvalidPlotParameterError(f"Longitude {self.longitude} is outside Sub-Saharan Africa bounds [-20, 52].")
        if not (-50.0 <= self.elevation_m <= 4600.0):
            raise InvalidPlotParameterError(f"Elevation {self.elevation_m}m is outside valid range [-50, 4600].")


@dataclass(frozen=True)
class CropManagementPlan:
    crop_type: str
    crop_variety: str
    agro_ecological_zone: str
    applied_nitrogen_kg_ha: float
    use_inorganic_fertilizer: bool
    use_organic_fertilizer: bool

    def __post_init__(self) -> None:
        if self.crop_type not in SUPPORTED_CROPS:
            raise InvalidPlotParameterError(f"Unsupported crop type: {self.crop_type}")
        if not (0.0 <= self.applied_nitrogen_kg_ha <= 250.0):
            raise InvalidPlotParameterError("Applied nitrogen must be between 0 and 250 kg/ha.")


@dataclass(frozen=True)
class ClimateScenarioAdjustment:
    rainfall_change_pct: float = 0.0
    temperature_delta_c: float = 0.0
    canopy_ndvi_adjustment: float = 0.0
    soil_ph_override: float = -1.0
    soil_nitrogen_override: float = -1.0


@dataclass(frozen=True)
class PlotSimulationRequest:
    location: LocationCoordinates
    management: CropManagementPlan
    climate_scenario: ClimateScenarioAdjustment


@dataclass(frozen=True)
class ShapContributionItem:
    feature_name: str
    display_label: str
    feature_value: str
    shap_impact_tha: float


@dataclass(frozen=True)
class NitrogenResponsePoint:
    nitrogen_kg_ha: float
    predicted_yield_tha: float
    marginal_gain_kg_per_kg_n: float


@dataclass(frozen=True)
class YieldPredictionSummary:
    catboost_yield_tha: float
    lightgbm_yield_tha: float
    ensemble_mean_tha: float
    confidence_interval_low_tha: float
    confidence_interval_high_tha: float
    regional_crop_average_tha: float
    yield_vs_regional_pct: float
    moisture_stress_flowering: float
    moisture_stress_grainfill: float
    risk_status_label: str
    top_shap_drivers: List[ShapContributionItem]
    agronomic_recommendations: List[str]
    engineered_feature_row: dict
