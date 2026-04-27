"""
Overall (composite) risk: weighted blend of performance, financial, geopolitical, dependency.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from analytics.cohort_risk_levels import assign_cohort_levels_list, is_cohort_level_mode, normalize_cohort_fractions

logger = logging.getLogger(__name__)


def _risk_level(score: float, levels: dict[str, dict[str, float]]) -> str:
    for name, bounds in levels.items():
        if bounds["min"] <= score < bounds["max"]:
            return name
    return "CRITICAL"


def calculate_overall_risk(
    supplier_kpis: pd.DataFrame,
    financial_risk: pd.DataFrame,
    geopolitical_risk: pd.DataFrame,
    dependency_risk: pd.DataFrame,
    overall_cfg: dict[str, Any],
) -> pd.DataFrame:
    """
    Merge four risk dimensions into a single overall risk score per supplier.

    Returns DataFrame:
        supplier_id, supplier_name, sm_country, data_quality_flag,
        performance_risk_score, performance_risk_level,
        financial_risk_score, financial_risk_level,
        geopolitical_risk_score, geopolitical_risk_level,
        dependency_risk_score, dependency_risk_level,
        overall_risk_score, overall_risk_level
    """
    weights = overall_cfg["weights"]
    levels = overall_cfg["risk_levels"]

    base = supplier_kpis[
        ["supplier_id", "supplier_name", "sm_country"]
        + (["data_quality_flag"] if "data_quality_flag" in supplier_kpis.columns else [])
        + ["performance_risk_score", "performance_risk_level"]
    ].copy()

    fin_cols = financial_risk[["supplier_id", "financial_risk_score", "financial_risk_level"]].copy()
    geo_cols = geopolitical_risk[["supplier_id", "geopolitical_risk_score", "geopolitical_risk_level"]].copy()
    dep_cols = dependency_risk[["supplier_id", "dependency_risk_score", "dependency_risk_level"]].copy()

    merged = base.merge(fin_cols, on="supplier_id", how="left")
    merged = merged.merge(geo_cols, on="supplier_id", how="left")
    merged = merged.merge(dep_cols, on="supplier_id", how="left")

    pillar_cols = {
        "performance": "performance_risk_score",
        "financial": "financial_risk_score",
        "geopolitical": "geopolitical_risk_score",
        "dependency": "dependency_risk_score",
    }

    overall_scores = []
    for _, row in merged.iterrows():
        available = {}
        for pillar, col in pillar_cols.items():
            val = row.get(col)
            if pd.notna(val):
                available[pillar] = float(val)

        if not available:
            overall_scores.append(None)
            continue

        total_w = sum(weights[p] for p in available)
        score = sum(available[p] * (weights[p] / total_w) for p in available)
        overall_scores.append(round(score, 2))

    merged["overall_risk_score"] = overall_scores

    omode = str(overall_cfg.get("level_assignment") or "absolute").strip().lower()
    if is_cohort_level_mode(omode):
        fr = normalize_cohort_fractions(overall_cfg.get("cohort_target_fractions"))
        merged["overall_risk_level"] = assign_cohort_levels_list(
            pd.to_numeric(merged["overall_risk_score"], errors="coerce"),
            list(fr),
            na_label="DATA_UNAVAILABLE",
        )
    else:
        merged["overall_risk_level"] = merged["overall_risk_score"].apply(
            lambda s: _risk_level(s, levels) if pd.notna(s) else "DATA_UNAVAILABLE"
        )

    logger.info(
        "Overall risk: %s",
        merged["overall_risk_level"].value_counts().to_dict(),
    )
    return merged
