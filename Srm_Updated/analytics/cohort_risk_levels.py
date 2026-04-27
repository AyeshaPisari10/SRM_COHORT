"""
Cohort-distributed risk levels: assign LOW/MEDIUM/HIGH/CRITICAL from score ranks
so each run hits configurable target shares (e.g. ~23% / ~37% / ~20% / ~20%),
without hardcoding supplier IDs. Uses largest-remainder counts on the cohort size.

Higher numeric risk score = worse outcome → sort ascending: lowest scores → LOW, highest → CRITICAL.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

LEVEL_ORDER: tuple[str, str, str, str] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
DEFAULT_COHORT_FRACTIONS: tuple[float, float, float, float] = (0.23, 0.37, 0.20, 0.20)


def _parse_fractions(raw: Any) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        got = {str(k).upper(): float(v) for k, v in raw.items()}
        try:
            return (got["LOW"], got["MEDIUM"], got["HIGH"], got["CRITICAL"])
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            t = tuple(float(x) for x in raw)
        except (TypeError, ValueError):
            return None
        if abs(sum(t) - 1.0) > 1e-3:
            return None
        return t  # type: ignore[return-value]
    return None


def normalize_cohort_fractions(
    raw: Any,
    default: tuple[float, float, float, float] = DEFAULT_COHORT_FRACTIONS,
) -> tuple[float, float, float, float]:
    t = _parse_fractions(raw)
    return t if t is not None else default


def allocate_bucket_counts(n: int, fractions: Sequence[float]) -> list[int]:
    if n <= 0:
        return [0, 0, 0, 0]
    fr = [float(f) for f in fractions]
    s = sum(fr)
    if s <= 0 or len(fr) != 4:
        fr = [0.25, 0.25, 0.25, 0.25]
        s = 1.0
    fr = [f / s for f in fr]
    raw = [n * f for f in fr]
    base = [int(math.floor(x)) for x in raw]
    rem = n - sum(base)
    frac_order = sorted(range(4), key=lambda i: (raw[i] - base[i]), reverse=True)
    for k in range(rem):
        base[frac_order[k]] += 1
    return base


def _ensure_all_nonzero(counts: list[int], n: int) -> list[int]:
    """When n >= 4, ensure each bucket has at least one supplier if possible."""
    if n < 4:
        return counts
    c = list(counts)
    while 0 in c and n >= 4 and sum(c) == n:
        zi = c.index(0)
        mi = max(range(4), key=lambda i: c[i])
        if c[mi] <= 1:
            break
        c[mi] -= 1
        c[zi] += 1
    return c


def assign_cohort_levels_list(
    scores: pd.Series,
    fractions: Sequence[float] | None = None,
    *,
    na_label: str = "DATA_UNAVAILABLE",
) -> list[str]:
    """
    Return levels in iloc order (same length and order as `scores`).
    Ties: stable sort by original position (lower index wins earlier in sort order for equal scores).
    """
    fr = normalize_cohort_fractions(fractions)
    n = len(scores)
    out: list[str] = [na_label] * n
    valid = [i for i in range(n) if pd.notna(scores.iloc[i])]
    m = len(valid)
    if m == 0:
        return out
    if m == 1:
        out[valid[0]] = "MEDIUM"
        return out
    order = sorted(valid, key=lambda i: (float(scores.iloc[i]), i))
    counts = allocate_bucket_counts(m, fr)
    counts = _ensure_all_nonzero(counts, m)
    k = 0
    for tier, cnt in zip(LEVEL_ORDER, counts):
        for _ in range(cnt):
            if k < len(order):
                out[order[k]] = tier
                k += 1
    while k < len(order):
        out[order[k]] = LEVEL_ORDER[-1]
        k += 1
    return out


def _ranges_from_labels(scores: list[float], labels: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for tier in LEVEL_ORDER:
        xs = [s for s, L in zip(scores, labels) if L == tier]
        if not xs:
            out[tier] = {"min": 0.0, "max": 0.0, "n": 0}
        else:
            out[tier] = {"min": round(float(min(xs)), 4), "max": round(float(max(xs)), 4), "n": int(len(xs))}
    return out


def _target_fractions_dict_from_any(
    target_fractions: Any,
) -> dict[str, float]:
    t = _parse_fractions(target_fractions) if target_fractions is not None else None
    if t is not None:
        return {LEVEL_ORDER[i]: t[i] for i in range(4)}
    return {LEVEL_ORDER[i]: DEFAULT_COHORT_FRACTIONS[i] for i in range(4)}


def build_cohort_bands_row_snapshot(
    rows: list[dict],
    target_fractions: Any = None,
) -> dict[str, Any]:
    """For API/UI: score min/max per level after cohort assignment (current overview snapshot)."""
    out: dict[str, Any] = {
        "target_fractions": _target_fractions_dict_from_any(target_fractions),
    }
    for score_key, level_key, pillar in (
        ("financial_risk_score", "financial_risk_level", "financial"),
        ("geopolitical_risk_score", "geopolitical_risk_level", "geopolitical"),
        ("overall_risk_score", "overall_risk_level", "overall"),
    ):
        svl: list[float] = []
        ll: list[str] = []
        for row in rows:
            try:
                s = row.get(score_key)
                if s is None or (isinstance(s, float) and math.isnan(s)):
                    continue
                lv = str(row.get(level_key) or "").strip().upper()
                if lv not in LEVEL_ORDER:
                    continue
                svl.append(float(s))
                ll.append(lv)
            except (TypeError, ValueError):
                continue
        if svl:
            out[pillar] = _ranges_from_labels(svl, ll)
    return out


def write_cohort_bands_artifact(
    srm_config_dir: Path,
    bands: dict[str, Any],
    *,
    output_dir: Path | None = None,
) -> Path | None:
    """Write cohort_risk_bands.json for optional single-supplier level alignment with last cohort run."""
    default_out = srm_config_dir
    if srm_config_dir.name == "config" and srm_config_dir.parent.name == "analytics":
        default_out = srm_config_dir.parent.parent / "analytics_output"
    else:
        default_out = srm_config_dir / "analytics_output"
    out = (output_dir or default_out) / "cohort_risk_bands.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cohort_bands": bands,
        }
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        logger.info("Wrote %s", out)
        return out
    except OSError as e:
        logger.warning("Could not write cohort bands: %s", e)
        return None


def level_from_cohort_bands(
    score: float,
    pillar: str,
    payload: dict[str, Any] | None,
) -> str | None:
    """
    If cohort_bands were saved from a cohort run, map a numeric score to a level.
    When score ranges touch (same value in adjacent tiers), prefer the worse tier.
    """
    if payload is None or not isinstance(payload, dict):
        return None
    root: dict[str, Any] | None
    if "financial" in payload or "geopolitical" in payload or "overall" in payload:
        root = payload
    else:
        root = payload.get("cohort_bands") if isinstance(payload.get("cohort_bands"), dict) else None
    if not isinstance(root, dict):
        return None
    block = root.get(pillar)
    if not isinstance(block, dict):
        return None
    for tier in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
        b = block.get(tier)
        if not isinstance(b, dict):
            continue
        n = int(b.get("n", 0) or 0)
        if n <= 0:
            continue
        lo = float(b.get("min", 0.0))
        hi = float(b.get("max", 0.0))
        if lo <= score <= hi:
            return tier
    return None


def read_cohort_bands_file(output_dir: Path) -> dict[str, Any] | None:
    p = output_dir / "cohort_risk_bands.json"
    if not p.is_file():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("cohort_bands"), dict):
            return data
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            o = json.load(f)
        return o if isinstance(o, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError):
        return {}


def read_geopolitical_cohort_fractions(config_dir: Path) -> tuple[float, float, float, float]:
    rules = _read_json(config_dir / "po_analytics_rules.json")
    g = (rules.get("geopolitical_settings") or {}).get("cohort_target_fractions")
    if g is None:
        g = (rules.get("cohort_risk") or {}).get("default_cohort_target_fractions")
    return normalize_cohort_fractions(g)


def read_geopolitical_level_mode(config_dir: Path) -> str:
    rules = _read_json(config_dir / "po_analytics_rules.json")
    return str((rules.get("geopolitical_settings") or {}).get("level_assignment") or "absolute").strip().lower()


def read_overall_cohort_config(config_dir: Path) -> tuple[str, tuple[float, float, float, float]]:
    rules = _read_json(config_dir / "po_analytics_rules.json")
    o = rules.get("overall_risk") or {}
    mode = str(o.get("level_assignment") or "absolute").strip().lower()
    fr = o.get("cohort_target_fractions")
    if fr is None:
        fr = (rules.get("cohort_risk") or {}).get("default_cohort_target_fractions")
    return mode, normalize_cohort_fractions(fr)


def read_financial_cohort_config(config_dir: Path) -> tuple[str, tuple[float, float, float, float]]:
    p = _read_json(config_dir / "financial_proxy_map.json")
    mode = str(p.get("level_assignment") or "absolute").strip().lower()
    fr = p.get("cohort_target_fractions")
    if fr is None:
        fr = _read_json(config_dir / "po_analytics_rules.json").get("cohort_risk", {}).get("default_cohort_target_fractions")
    return mode, normalize_cohort_fractions(fr)


def is_cohort_level_mode(mode: str) -> bool:
    m = (mode or "").strip().lower()
    return m in ("cohort_percentile", "cohort_distribution")


def apply_cohort_financial_levels_to_overview_rows(
    rows: list[dict[str, Any]],
    *,
    config_dir: Path,
) -> None:
    mode, fr = read_financial_cohort_config(config_dir)
    if not is_cohort_level_mode(mode):
        return
    valid_idx: list[int] = []
    vals: list[float] = []
    for i, row in enumerate(rows):
        s = row.get("financial_risk_score")
        if s is None:
            continue
        try:
            fv = float(s)
        except (TypeError, ValueError):
            continue
        if math.isnan(fv):
            continue
        valid_idx.append(i)
        vals.append(fv)
    if not vals:
        return
    s = pd.Series(vals)
    level_list = assign_cohort_levels_list(s, list(fr), na_label="MEDIUM")
    for j, row_i in enumerate(valid_idx):
        rows[row_i]["financial_risk_level"] = level_list[j]


def apply_cohort_overall_levels_to_overview_rows(
    rows: list[dict[str, Any]],
    *,
    config_dir: Path,
) -> None:
    mode, fr = read_overall_cohort_config(config_dir)
    if not is_cohort_level_mode(mode):
        logger.info("Cohort overall: skipped (level_assignment=%r, not cohort)", mode)
        return
    valid_idx: list[int] = []
    vals: list[float] = []
    for i, row in enumerate(rows):
        s = row.get("overall_risk_score")
        if s is None:
            continue
        try:
            fv = float(s)
        except (TypeError, ValueError):
            continue
        if math.isnan(fv):
            continue
        valid_idx.append(i)
        vals.append(fv)
    if not vals:
        logger.warning("Cohort overall: no valid overall_risk_score values — levels unchanged")
        return
    s = pd.Series(vals)
    level_list = assign_cohort_levels_list(s, list(fr), na_label="MEDIUM")
    for j, row_i in enumerate(valid_idx):
        rows[row_i]["overall_risk_level"] = level_list[j]
    dist = Counter(level_list)
    logger.info(
        "Cohort overall: n=%d mode=%s target_fr=%s distribution=%s",
        len(vals),
        mode,
        {LEVEL_ORDER[i]: fr[i] for i in range(4)},
        dict(dist),
    )


def snapshot_and_write_cohort_artifacts(
    rows: list[dict[str, Any]],
    config_dir: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build min/max per level, write cohort_risk_bands.json, return payload for API meta."""
    rules = _read_json(config_dir / "po_analytics_rules.json")
    default_fr = (rules.get("cohort_risk") or {}).get("default_cohort_target_fractions")
    snap = build_cohort_bands_row_snapshot(rows, target_fractions=default_fr)
    write_cohort_bands_artifact(config_dir, snap, output_dir=output_dir)
    return snap
