"""
Interactive Plotly Chart Builders for the Precision Agriculture Yield Prediction Dashboard.
Uses a cohesive Agricultural Canopy, Harvest Gold & Loam Soil color palette.
"""

from typing import List, Dict, Any
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.domain_models import ShapContributionItem, NitrogenResponsePoint

# Agricultural Theme Palette
CANOPY_DARK = "#12372A"
CANOPY_GREEN = "#2E7D32"
LEAF_OLIVE = "#558B2F"
SPROUT_MINT = "#66BB6A"
HARVEST_GOLD = "#D4A338"
TERRACOTTA_SOIL = "#C86428"
LOAM_BROWN = "#6D4C41"
PARCHMENT_BG = "#FAFBF8"
GRID_SAGE = "#DCE7D6"

CROP_AGRI_PALETTE = {
    "Maize": "#D4A338",             # Golden Maize Kernel
    "Beans_Legumes": "#2E7D32",     # Lush Legume Pod Green
    "Rice": "#00796B",              # Paddy Emerald Teal
    "Sorghum": "#C86428",           # Dryland Sorghum Terracotta
    "Millet": "#B8860B",            # Savannah Millet Ochre
    "Groundnut_Soybean": "#6D4C41", # Rich Soil Groundnut Brown
    "Wheat": "#E09F3E",             # Harvest Wheat Gold
    "Barley": "#558B2F",            # Highland Barley Olive
}


def _apply_agricultural_layout(fig: go.Figure, title_text: str, height: int = 410) -> go.Figure:
    """Applies warm parchment background, forest-green typography, and sage gridlines."""
    fig.update_layout(
        title=dict(text=title_text, font=dict(color=CANOPY_DARK, size=15.5, family="Arial")),
        paper_bgcolor=PARCHMENT_BG,
        plot_bgcolor="#FFFFFF",
        font=dict(color=CANOPY_DARK, family="Arial"),
        height=height,
        xaxis=dict(gridcolor=GRID_SAGE, zerolinecolor=GRID_SAGE),
        yaxis=dict(gridcolor=GRID_SAGE, zerolinecolor=GRID_SAGE),
    )
    return fig


def build_local_shap_chart(shap_items: List[ShapContributionItem]) -> go.Figure:
    """Builds a horizontal bar chart showing plot-level TreeSHAP feature contributions."""
    items_rev = list(reversed(shap_items))
    labels = [f"{item.display_label} ({item.feature_value})" for item in items_rev]
    impacts = [item.shap_impact_tha for item in items_rev]
    colors = [CANOPY_GREEN if val >= 0 else TERRACOTTA_SOIL for val in impacts]

    fig = go.Figure(
        go.Bar(
            x=impacts,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color=CANOPY_DARK, width=0.6)),
            text=[f"{val:+.3f} t/ha" for val in impacts],
            textposition="outside",
        )
    )
    _apply_agricultural_layout(
        fig,
        "🌿 Plot-Level TreeSHAP Attribution (Canopy Green = Boost, Terracotta = Stress)",
        height=415,
    )
    fig.update_layout(
        xaxis_title="SHAP Contribution to Plot Yield (t/ha)",
        yaxis_title="",
        margin=dict(l=15, r=60, t=48, b=35),
    )
    fig.add_vline(x=0.0, line_width=1.6, line_dash="dash", line_color=LOAM_BROWN)
    return fig


def build_nitrogen_response_chart(
    points: List[NitrogenResponsePoint],
    current_n_kg_ha: float,
    current_yield_tha: float,
) -> go.Figure:
    """Builds an interactive Nitrogen Fertilizer Response Curve for the selected plot."""
    n_vals = [p.nitrogen_kg_ha for p in points]
    y_vals = [p.predicted_yield_tha for p in points]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=n_vals,
            y=y_vals,
            mode="lines+markers",
            name="Canopy Yield Response",
            fill="tozeroy",
            fillcolor="rgba(46, 125, 50, 0.10)",
            line=dict(color=CANOPY_GREEN, width=3.5),
            marker=dict(size=8, color=SPROUT_MINT, line=dict(width=1.8, color=CANOPY_DARK)),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_n_kg_ha],
            y=[current_yield_tha],
            mode="markers+text",
            name="Selected Farmer Plan",
            text=[f"Plan: {current_n_kg_ha:.0f} kg N/ha ({current_yield_tha:.2f} t/ha)"],
            textposition="top center",
            marker=dict(size=15, color=HARVEST_GOLD, symbol="star", line=dict(width=1.5, color=CANOPY_DARK)),
        )
    )
    _apply_agricultural_layout(
        fig,
        "🌾 Simulated Nitrogen Fertilizer Response Curve (0 – 150 kg N/ha)",
        height=415,
    )
    fig.update_layout(
        xaxis_title="Applied Nitrogen Fertilizer (kg N/ha)",
        yaxis_title="Predicted Crop Yield (t/ha)",
        margin=dict(l=15, r=20, t=48, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_geospatial_yield_map(sample_df: pd.DataFrame, color_col: str = "yield_tha") -> go.Figure:
    """Builds an interactive Sub-Saharan Africa map with agricultural earth & canopy palettes."""
    fig = px.scatter_map(
        sample_df,
        lat="latitude",
        lon="longitude",
        color=color_col,
        size="yield_tha",
        size_max=10,
        zoom=2.7,
        center=dict(lat=2.5, lon=22.0),
        hover_name="plot_id",
        hover_data={
            "country": True,
            "crop_type": True,
            "agro_ecological_zone": True,
            "crop_variety": True,
            "yield_tha": ":.2f",
            "ndvi_flowering": ":.3f",
            "ph": ":.2f",
            "latitude": ":.3f",
            "longitude": ":.3f",
        },
        color_continuous_scale="YlGn" if color_col == "yield_tha" else None,
        color_discrete_map=CROP_AGRI_PALETTE if color_col == "crop_type" else None,
        map_style="carto-positron",
        height=540,
        title=f"🌍 Sub-Saharan Africa Multi-Crop Plot Atlas (Sampled n = {len(sample_df):,} GPS Plots)",
    )
    fig.update_layout(
        paper_bgcolor=PARCHMENT_BG,
        font=dict(color=CANOPY_DARK, family="Arial"),
        margin=dict(l=0, r=0, t=42, b=0),
    )
    return fig


def build_lead_time_progression_chart(lead_time_rows: List[Dict[str, Any]]) -> go.Figure:
    """Builds an interactive comparison of 90d, 60d, and 30d pre-harvest forecast performance."""
    df_lt = pd.DataFrame(lead_time_rows).sort_values(by="days_pre_harvest", ascending=False)
    horizons = [f"{int(r['days_pre_harvest'])} Days Pre-Harvest ({int(r['n_features'])} Features)" for _, r in df_lt.iterrows()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=horizons,
            y=df_lt["catboost_r2"],
            name="CatBoost GPU R² (Canopy Green)",
            marker_color=CANOPY_GREEN,
            text=[f"R²={v:.3f} (RMSE={e:.3f})" for v, e in zip(df_lt["catboost_r2"], df_lt["catboost_rmse"])],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=horizons,
            y=df_lt["lightgbm_r2"],
            name="LightGBM R² (Harvest Gold)",
            marker_color=HARVEST_GOLD,
            text=[f"R²={v:.3f} (RMSE={e:.3f})" for v, e in zip(df_lt["lightgbm_r2"], df_lt["lightgbm_rmse"])],
            textposition="outside",
        )
    )
    _apply_agricultural_layout(
        fig,
        "🌱 Pre-Harvest Lead-Time Forecast Skill (90d Early Vegetative vs. 60d Anthesis vs. 30d Grain-Fill)",
        height=420,
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Held-Out Out-of-Season R² Score", range=[0.70, 0.96], gridcolor=GRID_SAGE),
    )
    return fig


def build_subgroup_equity_chart(subgroup_rows: List[Dict[str, Any]], title_text: str) -> go.Figure:
    """Builds a grouped RMSE and MAE bar chart across subgroups using Canopy & Harvest tones."""
    df_sub = pd.DataFrame(subgroup_rows)
    labels = [f"{r['subgroup'].replace('_', '/')} (n={r['n_plots']:,})" for _, r in df_sub.iterrows()]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=df_sub["rmse"],
            name="RMSE (t/ha)",
            marker_color=CANOPY_GREEN,
            text=[f"{v:.3f}" for v in df_sub["rmse"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=df_sub["mae"],
            name="MAE (t/ha)",
            marker_color=HARVEST_GOLD,
            text=[f"{v:.3f}" for v in df_sub["mae"]],
            textposition="outside",
        )
    )
    _apply_agricultural_layout(fig, title_text, height=400)
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Prediction Error (t/ha — lower is better)", range=[0, max(df_sub["rmse"]) * 1.25], gridcolor=GRID_SAGE),
    )
    return fig
