#!/usr/bin/env python3
"""
_shared_enrichment.py — Shared helpers and constants for the trial-enrichment
pipeline (steps 03b onward).

This module centralises the methodological approaches used across all
downstream analyses so that the same implementation is used everywhere:

  1) Kaplan-Meier cumulative incidence  -->  km_cumulative_incidence(...)
  2) Schoenfeld log-rank sample size    -->  n_per_arm_schoenfeld(...)

The paper contains two distinct analysis paradigms. 

  • Theoretical (design) analysis (03b)
        - fixed target HR (e.g. 0.80)
        - strata: All / 75% / 50% / 25% / 10% / 5%

  • Real-world / supportive analyses (04b genetic, 04c MVPA, 04d antihtn)
        - observed stratum-specific HR (from Cox model)
        - strata: All / 75% / 50% / 25%

Use THEORETICAL_STRATA or REAL_WORLD_STRATA from this module
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as _stats
from lifelines import KaplanMeierFitter

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Administrative censoring date — harmonised across the entire pipeline.
ADMIN_CENSOR = pd.Timestamp("2022-05-31")

# Theoretical (design) analysis strata — used in 03b. Contains the most
# extreme top-5% stratum, which is only meaningful when sample size is being
# computed from a fixed design HR rather than an observed Cox HR.
THEORETICAL_STRATA = [
    ("All",     0.00),
    ("Top 75%", 0.25),
    ("Top 50%", 0.50),
    ("Top 25%", 0.75),
    ("Top 10%", 0.90),
    ("Top 5%",  0.95),
]

# Real-world / observed-HR analysis strata — used in 04b, 04c, 04d.
# Stops at top 25% because beyond that the per-stratum Cox model has too few
# events for a stable estimate.
REAL_WORLD_STRATA = [
    ("All",     0.00),
    ("Top 75%", 0.25),
    ("Top 50%", 0.50),
    ("Top 25%", 0.75),
]

# KM horizons used throughout
KM_HORIZONS = [5.0, 10.0]
KM_HORIZON_PRIMARY = 10.0

# Schoenfeld design defaults
DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
DEFAULT_ALLOC = 0.5  # 1:1 randomisation


# ──────────────────────────────────────────────────────────────────────────────
# Kaplan-Meier cumulative incidence
# ──────────────────────────────────────────────────────────────────────────────

def km_cumulative_incidence(
    times,
    events,
    horizon: float,
    *,
    min_events: int = 3,
    cap_at_max_followup: bool = True,
) -> float:
    """
    Kaplan-Meier cumulative incidence at `horizon` (in the same units as
    `times` - typically years).

    Returns 1 - S(T*), where T* = min(horizon, max observed follow-up) when
    `cap_at_max_followup=True` (the default).  Capping prevents the KM
    estimate from being read past the last observed event time, where the
    estimator is undefined (lifelines extrapolates as flat).

    Parameters
    ----------
    times : array-like of follow-up durations (>0)
    events : array-like of 0/1 event indicators
    horizon : target time at which to read the curve
    min_events : require at least this many events to fit
    cap_at_max_followup : if True, evaluate at min(horizon, max(times))

    Returns
    -------
    float in (0, 1) or NaN if the estimate cannot be produced.
    """
    sub = pd.DataFrame({"t": times, "e": events}).dropna()
    sub = sub[sub["t"] > 0]
    if len(sub) == 0:
        return np.nan
    if int(sub["e"].sum()) < min_events:
        return np.nan
    try:
        kmf = KaplanMeierFitter()
        kmf.fit(sub["t"].values, event_observed=sub["e"].values)
        if cap_at_max_followup:
            t_eval = min(float(horizon), float(sub["t"].max()))
        else:
            t_eval = float(horizon)
        return float(1.0 - kmf.predict(t_eval))
    except Exception:
        return np.nan


# ──────────────────────────────────────────────────────────────────────────────
# Schoenfeld log-rank sample size
# ──────────────────────────────────────────────────────────────────────────────

def n_per_arm_schoenfeld(
    p_ctrl: float,
    hr: float,
    *,
    power: float = DEFAULT_POWER,
    alpha: float = DEFAULT_ALPHA,
    alloc: float = DEFAULT_ALLOC,
) -> float:
    """
    N per arm (1:1 allocation) for a survival trial via the Schoenfeld (1981)
    log-rank formula, with the exact proportional-hazards survival mapping
    for the treated-arm cumulative incidence:

        D       = (z_{a/2} + z_B)^2 / [alloc x (1 - alloc) x (log HR)^2]
        p_trt   = 1 - (1 - p_ctrl)^HR              (exact PH mapping)
        N/arm   = ⌈ D / (p_ctrl + p_trt) ⌉

    Parameters
    ----------
    p_ctrl : control-arm KM cumulative incidence at the target horizon, in (0, 1).
    hr     : hazard ratio (treatment vs control). Must be in (0, 1) — i.e. a
             protective effect. NaN is returned for HR ≥ 1 because the trial is
             not feasible in this direction; callers can interpret the NaN as
             an "infeasibility" flag.
    power, alpha, alloc : design parameters (defaults: 80 % power, two-sided
             a = 0.05, equal allocation).

    Returns
    -------
    int (as a float) N per arm, or NaN if the design is infeasible / inputs
    are invalid.
    """
    if pd.isna(p_ctrl) or not (0.0 < p_ctrl < 1.0):
        return np.nan
    if pd.isna(hr) or not (0.0 < hr < 1.0):
        return np.nan
    za = _stats.norm.ppf(1.0 - alpha / 2.0)
    zb = _stats.norm.ppf(power)
    d = (za + zb) ** 2 / (alloc * (1.0 - alloc) * np.log(hr) ** 2)
    p_trt = 1.0 - (1.0 - p_ctrl) ** hr
    return float(np.ceil(d / (p_ctrl + p_trt)))


def p_trt_ph(p_ctrl: float, hr: float) -> float:
    """
    Treated-arm cumulative incidence implied by the proportional-hazards
    survival relationship: p_trt = 1 - (1 - p_ctrl)^HR.

    Returns NaN if either input is missing or out of range.
    """
    if pd.isna(p_ctrl) or pd.isna(hr):
        return np.nan
    if not (0.0 < p_ctrl < 1.0) or hr <= 0:
        return np.nan
    return float(1.0 - (1.0 - p_ctrl) ** hr)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience: stratum subsetting
# ──────────────────────────────────────────────────────────────────────────────

def get_stratum(df: pd.DataFrame, score_col: str, q_lower: float) -> pd.DataFrame:
    """Return rows where score_col ≥ its `q_lower` quantile (or full df if 0)."""
    if q_lower == 0.0:
        return df.copy()
    thr = df[score_col].quantile(q_lower)
    return df[df[score_col] >= thr].copy()
