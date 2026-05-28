"""Compute log-CRPS from a chap eval NetCDF file.

log-CRPS is the CRPS computed on log1p(disease_cases), which is the
preferred scoring rule for highly skewed count data (small, noisy,
seasonal). We use the sample-form CRPS:

    CRPS(F, y) = E|X - y| - 0.5 * E|X - X'|

estimated by averaging over the sample dimension.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xarray as xr


def crps_samples(samples: np.ndarray, obs: float) -> float:
    """CRPS for one (sample-vector, scalar-obs) pair."""
    if not np.isfinite(obs):
        return np.nan
    s = samples[np.isfinite(samples)]
    if s.size == 0:
        return np.nan
    term1 = float(np.mean(np.abs(s - obs)))
    # Pairwise expected absolute difference.
    s_sorted = np.sort(s)
    n = s_sorted.size
    weights = 2 * np.arange(1, n + 1) - n - 1
    term2 = float((weights * s_sorted).sum() / (n * n))
    return term1 - term2


def log_crps_from_dataset(ds: xr.Dataset) -> dict[str, float]:
    """Return mean log-CRPS across all (location, time_period, horizon)."""
    fcst = ds["forecast"]  # (location, time_period, horizon_distance, sample)
    obs = ds["observed"]  # (location, time_period)

    log_fcst = np.log1p(np.clip(fcst.values, 0, None))
    log_obs = np.log1p(np.clip(obs.values, 0, None))

    n_loc, n_tp, n_hz, _ = log_fcst.shape
    scores: list[float] = []
    for i in range(n_loc):
        for j in range(n_tp):
            y = log_obs[i, j]
            if not np.isfinite(y):
                continue
            for h in range(n_hz):
                scores.append(crps_samples(log_fcst[i, j, h], y))
    scores_arr = np.array([s for s in scores if np.isfinite(s)])
    return {
        "log_crps_mean": float(scores_arr.mean()) if scores_arr.size else float("nan"),
        "log_crps_median": float(np.median(scores_arr)) if scores_arr.size else float("nan"),
        "n_scored": int(scores_arr.size),
    }


def main(paths: list[str]) -> None:
    for p in paths:
        ds = xr.open_dataset(p)
        result = log_crps_from_dataset(ds)
        print(f"{Path(p).name}: {result}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: log_crps.py <eval.nc> [<eval.nc> ...]", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1:])
