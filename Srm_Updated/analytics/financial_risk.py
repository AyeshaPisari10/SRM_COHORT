"""
Financial risk scoring — ALL data fetched LIVE.

Data sources:
  - yfinance:  D/E ratio, current ratio, profit margins, 1yr price history
  - Finnhub:   company news sentiment (API key via function arg, env var, or config)

For each supplier:
1. Determine domain (material_class from PO data).
2. Resolve proxy ticker (direct parent override, or domain+region match).
3. Fetch fundamentals from yfinance, news from Finnhub.
4. Score six components from fetched data ONLY. No hardcoded defaults.
5. If a metric is unavailable, that component is excluded and weights redistributed.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd

from analytics import ssl_compat
from analytics.cohort_risk_levels import assign_cohort_levels_list, is_cohort_level_mode, read_financial_cohort_config

logger = logging.getLogger(__name__)

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    logger.error("yfinance is required — pip install yfinance")

try:
    import requests as _requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

NEGATIVE_KEYWORDS = frozenset({
    "lawsuit", "investigation", "recall", "downgrade", "loss", "debt",
    "default", "bankruptcy", "layoff", "decline", "miss", "warning",
    "fraud", "scandal", "fine", "penalty", "restructuring", "shutdown",
    "earnings miss", "profit warning", "guidance cut", "slowdown", "weak demand",
    "strike", "laid off", "layoffs", "downgraded", "rating agency", "junk",
    "liquidity crisis", "margin call", "insider selling", "probe into",
    "antitrust", "subpoena", "class action", "impairment",
})


def _risk_level(score: float, levels: dict[str, dict[str, float]]) -> str:
    for name, bounds in levels.items():
        if bounds["min"] <= score < bounds["max"]:
            return name
    return "CRITICAL"


def _load_proxy_config(config_dir: Path) -> dict[str, Any]:
    path = config_dir / "financial_proxy_map.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── yfinance fetcher ──────────────────────────────────────────────────

def _fetch_yfinance_data(ticker: str, cache: dict[str, dict | None]) -> dict[str, Any] | None:
    """Fetch financial fundamentals + 1yr price history from yfinance."""
    key = f"yf:{ticker}"
    if key in cache:
        return cache[key]

    if not HAS_YFINANCE:
        cache[key] = None
        return None

    try:
        sess = ssl_compat.get_yfinance_session()
        t = yf.Ticker(ticker, session=sess) if sess is not None else yf.Ticker(ticker)
        info = t.info or {}
        hist = t.history(period="1y")
        if hist.empty:
            logger.warning("yfinance: no price data for %s", ticker)
            cache[key] = None
            return None

        daily_returns = hist["Close"].pct_change(fill_method=None).dropna()
        volatility = float(daily_returns.std()) if len(daily_returns) > 5 else None
        annual_return = (
            float((hist["Close"].iloc[-1] / hist["Close"].iloc[0]) - 1)
            if len(hist) > 1 else None
        )

        raw_de = info.get("debtToEquity")
        raw_cr = info.get("currentRatio")
        raw_pm = info.get("profitMargins")

        result = {
            "ticker": ticker,
            "source": "yfinance",
            "debt_to_equity": float(raw_de) / 100.0 if raw_de is not None else None,
            "current_ratio": float(raw_cr) if raw_cr is not None else None,
            "profit_margin_pct": float(raw_pm) * 100.0 if raw_pm is not None else None,
            "annual_return": annual_return,
            "daily_volatility": volatility,
            "company_name": info.get("shortName", info.get("longName", "")),
        }
        cache[key] = result
        return result

    except Exception as e:
        logger.warning("yfinance fetch failed for %s: %s", ticker, e)
        cache[key] = None
        return None


# ── Finnhub fetcher ───────────────────────────────────────────────────

def _finnhub_symbol_candidates(ticker: str) -> list[str]:
    raw = (ticker or "").strip()
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for s in (raw, raw.split(".", 1)[0] if "." in raw else ""):
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _fetch_finnhub_news(ticker: str, api_key: str, cache: dict[str, Any]) -> dict[str, Any] | None:
    """
    Fetch company news from Finnhub for the last 30 days.
    Scores sentiment by counting negative-keyword headlines.
    Tries full ticker (e.g. 9938.TW) then base symbol — Finnhub coverage varies by exchange.
    """
    key = f"fh:{ticker}"
    if key in cache:
        return cache[key]

    if not HAS_REQUESTS or not api_key:
        cache[key] = None
        return None

    try:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=30)
        articles: list[Any] | None = None
        used_sym = ""
        for fh_sym in _finnhub_symbol_candidates(ticker):
            url = (
                f"https://finnhub.io/api/v1/company-news"
                f"?symbol={quote(fh_sym)}"
                f"&from={start.strftime('%Y-%m-%d')}"
                f"&to={end.strftime('%Y-%m-%d')}"
                f"&token={api_key}"
            )
            r = ssl_compat.http_get(url)
            r.raise_for_status()
            cand = r.json()
            if not isinstance(cand, list):
                continue
            if len(cand) > 0:
                articles = cand
                used_sym = fh_sym
                break
        if not articles:
            cache[key] = None
            return None

        total_articles = len(articles)
        negative_count = 0
        for a in articles:
            blob = (a.get("headline", "") + " " + a.get("summary", "")).lower()
            if any(kw in blob for kw in NEGATIVE_KEYWORDS):
                negative_count += 1

        vol_signal = min(18.0, math.sqrt(float(total_articles)) * 2.2) if total_articles > 0 else 0.0
        news_risk = min(100.0, negative_count * 24 + vol_signal) if total_articles > 0 else None

        result = {
            "ticker": used_sym,
            "source": "finnhub",
            "total_articles": total_articles,
            "negative_articles": negative_count,
            "news_sentiment_risk": news_risk,
            "finnhub_symbol_used": used_sym,
            "sample_headlines": [
                a.get("headline", "")[:100]
                for a in articles[:3]
            ],
        }
        cache[key] = result
        return result

    except Exception as e:
        logger.debug("Finnhub news fetch failed for %s: %s", ticker, e)
        cache[key] = None
        return None


# ── Domain / ticker resolution ────────────────────────────────────────

def _resolve_supplier_domain(
    supplier_id: str,
    po_data: pd.DataFrame,
    material_master: pd.DataFrame,
) -> str:
    mat_col = "material" if "material" in po_data.columns else "material_code"
    sup_pos = po_data[po_data["supplier_id"].astype(str) == str(supplier_id)]
    if sup_pos.empty:
        return "_unknown"
    materials = sup_pos[mat_col].unique()
    mm = material_master.copy()
    mm["material_code"] = mm["material_code"].astype(str)
    matched = mm[mm["material_code"].isin(materials)]
    if matched.empty:
        return "_unknown"
    return matched["material_class"].mode().iloc[0] if len(matched) > 0 else "_unknown"


def _resolve_ticker(
    supplier_id: str,
    domain: str,
    country: str,
    proxy_cfg: dict[str, Any],
) -> tuple[str | None, str]:
    overrides = proxy_cfg.get("direct_overrides", {})
    if supplier_id in overrides:
        entry = overrides[supplier_id]
        return entry["ticker"], f"direct_parent: {entry['reason']}"

    domain_map = proxy_cfg.get("domain_region_proxy", {})
    domain_entry = domain_map.get(domain, {})

    if country in domain_entry:
        entry = domain_entry[country]
        return entry["ticker"], f"proxy: {domain}/{country} → {entry['company']}"

    if "_default" in domain_entry:
        entry = domain_entry["_default"]
        return entry["ticker"], f"proxy: {domain}/_default → {entry['company']}"

    return None, f"no_proxy_found: domain={domain}, country={country}"


# ── Scoring ───────────────────────────────────────────────────────────

def _score_components(
    yf_data: dict[str, Any] | None,
    fh_data: dict[str, Any] | None,
    weights: dict[str, float],
) -> tuple[dict[str, float | None], float | None]:
    """
    Score financial risk from LIVE fetched data only.
    If a metric is None, exclude that component and renormalize weights.
    """
    if yf_data is None and fh_data is None:
        return {k: None for k in weights}, None

    de = yf_data.get("debt_to_equity") if yf_data else None
    cr = yf_data.get("current_ratio") if yf_data else None
    pm = yf_data.get("profit_margin_pct") if yf_data else None
    vol = yf_data.get("daily_volatility") if yf_data else None
    ret = yf_data.get("annual_return") if yf_data else None
    news = fh_data.get("news_sentiment_risk") if fh_data else None

    scored: dict[str, float | None] = {
        "debt_risk": min(100.0, max(0.0, de * 30.0)) if de is not None else None,
        "liquidity_risk": max(0.0, min(100.0, (2.0 - cr) * 60.0)) if cr is not None else None,
        "profitability_risk": max(0.0, min(100.0, (10.0 - pm) * 12.0)) if pm is not None else None,
        "volatility_risk": min(100.0, max(0.0, vol * 4000.0)) if vol is not None else None,
        "market_trend_risk": max(0.0, min(100.0, -ret * 200.0)) if ret is not None else None,
        "news_sentiment_risk": news,
    }

    available = {k: v for k, v in scored.items() if v is not None and k in weights}
    if not available:
        return scored, None

    total_w = sum(weights[k] for k in available)
    if total_w == 0:
        return scored, None

    composite = sum(available[k] * (weights[k] / total_w) for k in available)
    return scored, round(max(0.0, min(100.0, composite)), 2)


# ── Main entry ────────────────────────────────────────────────────────

def calculate_financial_risk(
    supplier_kpis: pd.DataFrame,
    config_dir: Path,
    po_data: pd.DataFrame | None = None,
    material_master: pd.DataFrame | None = None,
    finnhub_api_key: str | None = None,
) -> pd.DataFrame:
    """
    Calculate financial risk for every supplier.
    ALL data fetched live from yfinance + Finnhub. Zero hardcoded values.
    """
    proxy_cfg = _load_proxy_config(config_dir)
    weights = proxy_cfg["financial_risk_weights"]
    levels = proxy_cfg["risk_levels"]

    api_key = (
        (finnhub_api_key or "").strip()
        or os.environ.get("FINNHUB_API_KEY", "").strip()
        or str(proxy_cfg.get("finnhub_api_key", "")).strip()
    )
    if api_key:
        logger.info("Finnhub API key detected — will fetch company news")
    else:
        logger.info("No Finnhub API key — news sentiment component will be skipped")

    yf_cache: dict[str, dict | None] = {}
    fh_cache: dict[str, Any] = {}

    rows = []
    for _, sup in supplier_kpis.iterrows():
        sid = str(sup["supplier_id"])
        country = str(sup.get("sm_country", "UNKNOWN")).strip()

        domain = "_unknown"
        if po_data is not None and material_master is not None:
            domain = _resolve_supplier_domain(sid, po_data, material_master)

        ticker, mapping_reason = _resolve_ticker(sid, domain, country, proxy_cfg)

        yf_data = None
        fh_data = None
        if ticker:
            yf_data = _fetch_yfinance_data(ticker, yf_cache)
            if api_key:
                fh_data = _fetch_finnhub_news(ticker, api_key, fh_cache)

        scored_components, composite = _score_components(yf_data, fh_data, weights)

        rows.append({
            "supplier_id": sid,
            "supplier_name": sup.get("supplier_name", ""),
            "sm_country": country,
            "domain": domain,
            "proxy_ticker": ticker or "NONE",
            "mapping_reason": mapping_reason,
            "debt_risk": scored_components.get("debt_risk"),
            "liquidity_risk": scored_components.get("liquidity_risk"),
            "profitability_risk": scored_components.get("profitability_risk"),
            "volatility_risk": scored_components.get("volatility_risk"),
            "market_trend_risk": scored_components.get("market_trend_risk"),
            "news_sentiment_risk": scored_components.get("news_sentiment_risk"),
            "financial_risk_score": composite,
            "financial_risk_level": (
                _risk_level(composite, levels) if composite is not None
                else "DATA_UNAVAILABLE"
            ),
            "data_source_yfinance": yf_data.get("ticker", "NONE") if yf_data else "NONE",
            "data_source_finnhub": fh_data.get("ticker", "NONE") if fh_data else "NONE",
            "finnhub_news_total": fh_data.get("total_articles", 0) if fh_data else 0,
            "finnhub_news_negative": fh_data.get("negative_articles", 0) if fh_data else 0,
        })

    df = pd.DataFrame(rows)
    fmode, ffrac = read_financial_cohort_config(config_dir)
    if is_cohort_level_mode(fmode):
        df["financial_risk_level"] = assign_cohort_levels_list(
            pd.to_numeric(df["financial_risk_score"], errors="coerce"),
            list(ffrac),
            na_label="DATA_UNAVAILABLE",
        )
    available = df[df["financial_risk_level"] != "DATA_UNAVAILABLE"]
    logger.info(
        "Financial risk (LIVE): %d scored, %d unavailable. Distribution: %s",
        len(available),
        len(df) - len(available),
        available["financial_risk_level"].value_counts().to_dict() if len(available) > 0 else {},
    )
    return df
