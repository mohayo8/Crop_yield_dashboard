"""
Spatial Baseline Repository resolving SoilGrids, ERA5, and MODIS environmental profiles
from simple farmer/extension location inputs via cKDTree nearest-neighbor lookup.
"""

import json
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from dashboard.domain_models import LocationCoordinates, ArtifactLoadError


class SpatialBaselineRepository:
    """Provides fast spatial lookup over the 50,000 real GPS-referenced SSA plots."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._df = self._load_engineered_dataset()
        self._report = self._load_model_report()
        self._spatial_tree = cKDTree(self._df[["latitude", "longitude"]].values)

    def _load_engineered_dataset(self) -> pd.DataFrame:
        csv_path = self._base_dir / "outputs" / "data" / "real_ssa_8crops_50k_engineered.csv"
        if not csv_path.exists():
            raise ArtifactLoadError(f"Engineered dataset not found at {csv_path}")
        return pd.read_csv(csv_path)

    def _load_model_report(self) -> Dict[str, Any]:
        report_path = self._base_dir / "outputs" / "real_model_report.json"
        if not report_path.exists():
            raise ArtifactLoadError(f"Model report not found at {report_path}")
        with open(report_path, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._df

    @property
    def report(self) -> Dict[str, Any]:
        return self._report

    def get_country_presets(self) -> Dict[str, Dict[str, Any]]:
        """Returns representative median coordinates, elevation, and AEZ for each SSA country."""
        presets: Dict[str, Dict[str, Any]] = {}
        for country, group in self._df.groupby("country"):
            mode_aez = str(group["agro_ecological_zone"].mode().iloc[0])
            presets[str(country)] = {
                "latitude": round(float(group["latitude"].median()), 3),
                "longitude": round(float(group["longitude"].median()), 3),
                "elevation_m": round(float(group["elevation"].median()), 0),
                "default_aez": mode_aez,
                "n_plots": int(len(group)),
            }
        return dict(sorted(presets.items(), key=lambda item: -item[1]["n_plots"]))

    def resolve_nearest_plot_baseline(
        self,
        coords: LocationCoordinates,
        crop_type: str,
        k_neighbors: int = 12,
    ) -> Dict[str, Any]:
        """Interpolates the local environmental baseline using inverse-distance weighting."""
        query_pt = np.array([[coords.latitude, coords.longitude]])
        dists, idxs = self._spatial_tree.query(query_pt, k=k_neighbors)
        neighbor_df = self._df.iloc[idxs[0]].copy()

        weights = 1.0 / np.maximum(dists[0], 0.02) ** 1.5
        weights /= weights.sum()

        baseline: Dict[str, Any] = {}
        numeric_cols = neighbor_df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            baseline[col] = float(np.sum(neighbor_df[col].values * weights))

        baseline["country"] = coords.country
        baseline["crop_type"] = crop_type
        baseline["agro_ecological_zone"] = str(neighbor_df["agro_ecological_zone"].mode().iloc[0])
        baseline["crop_variety"] = "Improved_OPV"
        return baseline

    def get_regional_crop_mean_yield(self, country: str, crop_type: str) -> float:
        """Returns historical mean yield (t/ha) for the selected crop and country."""
        sub = self._df[(self._df["country"] == country) & (self._df["crop_type"] == crop_type)]
        if len(sub) >= 5:
            return round(float(sub["yield_tha"].mean()), 3)
        crop_sub = self._df[self._df["crop_type"] == crop_type]
        return round(float(crop_sub["yield_tha"].mean()), 3)

    def sample_geospatial_plots(
        self,
        crop_filter: List[str],
        country_filter: List[str],
        max_points: int = 3500,
    ) -> pd.DataFrame:
        """Returns a stratified sample of real GPS plots for fast interactive map rendering."""
        mask = pd.Series(True, index=self._df.index)
        if crop_filter:
            mask &= self._df["crop_type"].isin(crop_filter)
        if country_filter:
            mask &= self._df["country"].isin(country_filter)
        filtered = self._df[mask]
        if len(filtered) > max_points:
            return filtered.sample(n=max_points, random_state=42).copy()
        return filtered.copy()
