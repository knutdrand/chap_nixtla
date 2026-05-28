"""Pooled panel regression: does spraying lower deseasonalized malaria cases?

Pipeline
--------
1. Load ``chap_data_level5_with_spray.csv``.
2. For each sector, fit STL (period=12) on log1p(disease_cases) — same
   decomposition the ``mstl_arima`` model relies on — and recover
   ``deseasonalized = trend + remainder``.
3. Build a long panel: (sector, time, deseasonalized, lag1, spray covariates).
4. Within-transform (sector-demean) both ``y`` and all regressors — this is
   the fixed-effects within estimator and is equivalent to including a
   dummy per sector, but cheap with 406 sectors.
5. OLS on the demeaned variables. Use cluster-robust standard errors with
   sectors as the cluster — addresses autocorrelation within sector and
   heteroskedasticity across sectors.
6. Print the coefficient table and a one-line readback per covariate.

Run with:
    uv run python -m scripts.spray_panel_regression
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL

from chap_nixtla.io_utils import detect_frequency, period_to_timestamp
from chap_nixtla.paths import data_dir

DEFAULT_CSV = data_dir() / "chap_data_level5_with_spray.csv"
SPRAY_COLS = ["sprayed_this_season", "sprayed_last_season", "sprayed_both"]
DEFAULT_TEMP_COL = "mean_temperature"
DEFAULT_RAIN_COL = "rainfall_chirps"
DEFAULT_MAX_LAG = 3
SEASON_PERIOD = 12
MIN_OBS_PER_SECTOR = 2 * SEASON_PERIOD + 1  # STL needs >= this


def _lag_range(max_lag: int) -> tuple[int, ...]:
    return tuple(range(max_lag + 1))


def _deseason(arr: np.ndarray) -> np.ndarray | None:
    if not np.isfinite(arr).all():
        return None
    res = STL(arr, period=SEASON_PERIOD, robust=True).fit()
    return res.trend + res.resid


def deseasonalize_sector(sub: pd.DataFrame, temp_col: str, rain_col: str) -> pd.DataFrame:
    sub = sub.sort_values("ds").reset_index(drop=True)
    if len(sub) < MIN_OBS_PER_SECTOR:
        return pd.DataFrame()
    y = np.log1p(pd.to_numeric(sub["disease_cases"], errors="coerce").clip(lower=0).to_numpy())
    y_des = _deseason(y)
    if y_des is None:
        return pd.DataFrame()

    out = sub[["unique_id", "ds"] + SPRAY_COLS].copy()
    out["deseasonalized"] = y_des

    if temp_col in sub.columns:
        t = pd.to_numeric(sub[temp_col], errors="coerce").to_numpy()
        out["deseasonalized_temp"] = _deseason(t) if np.isfinite(t).all() else np.nan
    if rain_col in sub.columns:
        r = pd.to_numeric(sub[rain_col], errors="coerce").to_numpy()
        out["deseasonalized_rain"] = _deseason(r) if np.isfinite(r).all() else np.nan
    return out


def build_panel(
    csv_path: Path,
    temp_col: str = DEFAULT_TEMP_COL,
    rain_col: str = DEFAULT_RAIN_COL,
    max_lag: int = DEFAULT_MAX_LAG,
) -> pd.DataFrame:
    raw = pd.read_csv(csv_path)
    freq = detect_frequency(raw)
    raw = raw.copy()
    raw["unique_id"] = raw["location"].astype(str)
    raw["ds"] = raw["time_period"].apply(lambda p: period_to_timestamp(p, freq))
    for c in SPRAY_COLS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0).astype(float)

    parts = []
    for _, sub in raw.groupby("unique_id", sort=False):
        decomp = deseasonalize_sector(sub, temp_col=temp_col, rain_col=rain_col)
        if not decomp.empty:
            parts.append(decomp)
    panel = pd.concat(parts, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)

    # Per-sector lag-1 of the deseasonalized case series.
    panel["lag1"] = panel.groupby("unique_id")["deseasonalized"].shift(1)
    drop_cols = ["lag1"]

    # Lagged weather anomalies (0..max_lag months) — biological transmission
    # delay through the mosquito life-cycle plus Plasmodium incubation.
    for base, src in (("temp", "deseasonalized_temp"), ("rain", "deseasonalized_rain")):
        if src not in panel.columns:
            continue
        for k in _lag_range(max_lag):
            col = f"deseasonalized_{base}_lag{k}" if k > 0 else f"deseasonalized_{base}"
            if k > 0:
                panel[col] = panel.groupby("unique_id")[src].shift(k)
            drop_cols.append(col)

    panel = panel.dropna(subset=drop_cols).reset_index(drop=True)
    return panel


def lagged_names(base: str, max_lag: int = DEFAULT_MAX_LAG) -> list[str]:
    return [f"deseasonalized_{base}" if k == 0 else f"deseasonalized_{base}_lag{k}"
            for k in _lag_range(max_lag)]


def fit_panel_model(
    panel: pd.DataFrame,
    temp_regressors: list[str],
    rain_regressors: list[str],
    standardize: bool = True,
):
    regressors = ["lag1"] + SPRAY_COLS + temp_regressors + rain_regressors
    demeaned = within_demean(panel, ["deseasonalized"] + regressors, group="unique_id")
    continuous_regressors = temp_regressors + rain_regressors
    sds: dict[str, float] = {}
    if standardize and continuous_regressors:
        demeaned, sds = standardize_columns(demeaned, continuous_regressors)
    y = demeaned["deseasonalized"].to_numpy()
    X = demeaned[regressors].to_numpy()
    model = sm.OLS(y, X, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={"groups": panel["unique_id"].to_numpy()},
    )
    return model, regressors, sds


def within_demean(df: pd.DataFrame, columns: list[str], group: str) -> pd.DataFrame:
    g = df.groupby(group)
    means = g[columns].transform("mean")
    out = df.copy()
    out[columns] = df[columns].to_numpy() - means.to_numpy()
    return out


def standardize_columns(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Divide each ``columns`` value by its overall SD (no centering — this
    function is meant to run *after* ``within_demean`` so the mean is 0 already).
    Returns the rescaled dataframe and a dict of the SDs used."""
    out = df.copy()
    sds: dict[str, float] = {}
    for c in columns:
        s = float(out[c].std(ddof=1))
        sds[c] = s
        if s > 0:
            out[c] = out[c] / s
    return out, sds


def main() -> None:
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    temp_col = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TEMP_COL
    rain_col = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_RAIN_COL
    print(
        f"Loading {csv} (temperature: {temp_col}, rainfall: {rain_col})",
        flush=True,
    )
    panel = build_panel(csv, temp_col=temp_col, rain_col=rain_col)
    print(
        f"Panel: {len(panel)} obs across {panel['unique_id'].nunique()} sectors "
        f"({panel['ds'].min().date()} → {panel['ds'].max().date()})",
        flush=True,
    )

    temp_regressors = lagged_names("temp") if "deseasonalized_temp" in panel.columns else []
    rain_regressors = lagged_names("rain") if "deseasonalized_rain" in panel.columns else []
    continuous_regressors = temp_regressors + rain_regressors
    model, regressors, sds = fit_panel_model(panel, temp_regressors, rain_regressors, standardize=True)

    coef_table = pd.DataFrame(
        {
            "coef": model.params,
            "cluster_se": model.bse,
            "t": model.tvalues,
            "p": model.pvalues,
            "ci_lo": model.conf_int()[:, 0],
            "ci_hi": model.conf_int()[:, 1],
        },
        index=regressors,
    )
    print("\nWithin (sector-FE) OLS with sector-clustered SEs")
    print(f"  n_obs={int(model.nobs)}, n_sectors={panel['unique_id'].nunique()}, "
          f"R²_within={model.rsquared:.4f}")
    print(coef_table.round(5).to_string(), flush=True)

    if continuous_regressors:
        print("\nStandardization (within-sector SD used to rescale weather covariates):")
        for c in continuous_regressors:
            unit_label = "°C" if c.startswith("deseasonalized_temp") else "mm"
            print(f"  {c:>26s}: 1 SD = {sds[c]:.4f} {unit_label}")

    print("\nReadback (continuous covariates standardized; binary indicators on 0/1):")
    readback_cols = list(SPRAY_COLS) + temp_regressors + rain_regressors
    for cov in readback_cols:
        b = float(model.params[regressors.index(cov)])
        p = float(model.pvalues[regressors.index(cov)])
        sign = "↓ lower" if b < 0 else "↑ higher"
        if cov.startswith("deseasonalized_temp"):
            lag = cov.removeprefix("deseasonalized_temp").lstrip("_") or "lag0"
            unit = f"per 1 SD of deseasonalized {temp_col} ({lag})"
        elif cov.startswith("deseasonalized_rain"):
            lag = cov.removeprefix("deseasonalized_rain").lstrip("_") or "lag0"
            unit = f"per 1 SD of deseasonalized {rain_col} ({lag})"
        else:
            unit = "after spraying"
        pct = (np.exp(b) - 1) * 100
        print(
            f"  {cov:>26s}: β={b:+.5f} (~{pct:+.2f}% cases)  p={p:.4g}  "
            f"=> {sign} {unit} "
            f"({'significant' if p < 0.05 else 'not significant at 5%'})"
        )

    for label, group_cols in [
        ("temperature", temp_regressors),
        ("rainfall",    rain_regressors),
    ]:
        if not group_cols:
            continue
        cum = sum(float(model.params[regressors.index(c)]) for c in group_cols)
        pct = (np.exp(cum) - 1) * 100
        print(
            f"\n  Cumulative {label} effect (sum of lags 0-3, standardized): "
            f"β_cum={cum:+.5f}  ≈ {pct:+.3f}% cases per +1 SD sustained anomaly"
        )


if __name__ == "__main__":
    main()
