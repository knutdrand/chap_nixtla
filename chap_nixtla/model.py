"""StatsForecast wrapper that produces sample-based forecasts for chap.

Design notes
------------
- Fit happens at predict time on `historic_data` (chap's backtester re-trains
  per split anyway, so persisting model state buys nothing and Nixtla models
  are not always trivially pickled across versions).
- We fit on log1p(y) by default. Probabilistic samples are drawn from the
  parametric predictive Normal at the per-step mean and sigma (sigma derived
  from a level=68.27 prediction interval), then mapped back via expm1 and
  clipped to non-negative integers.
- No future covariates are required. Seasonality is captured inside the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoARIMA,
    AutoCES,
    AutoETS,
    AutoTheta,
    MSTL,
    SeasonalNaive,
)

from chap_nixtla.config import ModelConfig
from chap_nixtla.io_utils import detect_frequency, period_to_timestamp, to_long_panel

# 68.27% interval ~ +/- 1 sigma under Gaussian; use this to back out sigma.
SIGMA_LEVEL = 68


@dataclass
class _FitInputs:
    panel: pd.DataFrame
    freq: str
    season_length: int


def _season_length(cfg: ModelConfig, freq: str) -> int:
    return cfg.season_length_weekly if freq.startswith("W") else cfg.season_length_monthly


def _build_model(cfg: ModelConfig, season_length: int):
    cls = cfg.model_class
    if cls == "auto_arima":
        return AutoARIMA(
            season_length=season_length,
            approximation=cfg.arima_approximation,
            stepwise=cfg.arima_stepwise,
        )
    if cls == "auto_ets":
        return AutoETS(season_length=season_length, model="ZZZ")
    if cls == "auto_theta":
        return AutoTheta(season_length=season_length)
    if cls == "auto_ces":
        return AutoCES(season_length=season_length)
    if cls == "mstl_arima":
        return MSTL(
            season_length=season_length,
            trend_forecaster=AutoARIMA(
                approximation=cfg.arima_approximation,
                stepwise=cfg.arima_stepwise,
            ),
        )
    if cls == "seasonal_naive":
        return SeasonalNaive(season_length=season_length)
    raise ValueError(f"Unknown model_class: {cls}")


def _prepare(historic_df: pd.DataFrame, cfg: ModelConfig) -> _FitInputs:
    freq = detect_frequency(historic_df)
    panel = to_long_panel(historic_df, freq)
    panel = panel.dropna(subset=["y"])
    if cfg.log_transform:
        panel["y"] = np.log1p(panel["y"].clip(lower=0))
    return _FitInputs(panel=panel, freq=freq, season_length=_season_length(cfg, freq))


class NixtlaModel:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def predict(
        self,
        historic_df: pd.DataFrame,
        future_df: pd.DataFrame,
    ) -> pd.DataFrame:
        cfg = self.cfg
        rng = np.random.default_rng(cfg.random_seed)

        inputs = _prepare(historic_df, cfg)
        model = _build_model(cfg, inputs.season_length)

        # Horizon = number of future rows per location. Chap uses the same
        # horizon for every location in a split, but compute conservatively.
        horizons = future_df.groupby("location").size()
        horizon = int(horizons.max())

        sf = StatsForecast(models=[model], freq=inputs.freq, n_jobs=1)
        fcst = sf.forecast(df=inputs.panel, h=horizon, level=[SIGMA_LEVEL])

        model_col = type(model).__name__  # e.g. "AutoARIMA"
        lo_col = f"{model_col}-lo-{SIGMA_LEVEL}"
        hi_col = f"{model_col}-hi-{SIGMA_LEVEL}"

        mean = fcst[model_col].to_numpy()
        if lo_col in fcst.columns and hi_col in fcst.columns:
            sigma = (fcst[hi_col].to_numpy() - fcst[lo_col].to_numpy()) / (
                2.0 * norm.ppf(0.5 + SIGMA_LEVEL / 200.0)
            )
        else:
            # Fallback: degenerate spread; chap will get near-deterministic samples.
            sigma = np.full_like(mean, 1e-3, dtype=float)
        sigma = np.where(np.isfinite(sigma) & (sigma > 0), sigma, 1e-3)

        fcst_idx = fcst.copy()
        fcst_idx["unique_id"] = fcst_idx["unique_id"].astype(str)
        # Index by (unique_id, ds) for lookup.
        fcst_idx = fcst_idx.set_index(["unique_id", "ds"])

        future = future_df.copy()
        future["unique_id"] = future["location"].astype(str)
        future["ds"] = future["time_period"].apply(
            lambda p: period_to_timestamp(p, inputs.freq)
        )

        n_samples = cfg.n_samples
        out_rows = []
        for _, row in future.iterrows():
            key = (row["unique_id"], row["ds"])
            if key in fcst_idx.index:
                fr = fcst_idx.loc[key]
                mu = float(fr[model_col])
                if lo_col in fcst_idx.columns:
                    sd = float(
                        (fr[hi_col] - fr[lo_col])
                        / (2.0 * norm.ppf(0.5 + SIGMA_LEVEL / 200.0))
                    )
                else:
                    sd = 1e-3
                if not np.isfinite(sd) or sd <= 0:
                    sd = 1e-3
            else:
                # Location unseen in training: fall back to historic mean of all locations.
                mu_raw = float(pd.to_numeric(historic_df["disease_cases"], errors="coerce").mean())
                mu = float(np.log1p(max(0.0, mu_raw))) if cfg.log_transform else mu_raw
                sd = 1.0

            draws = rng.normal(loc=mu, scale=sd, size=n_samples)
            if cfg.log_transform:
                draws = np.expm1(draws)
            draws = np.clip(draws, a_min=0.0, a_max=None)

            entry = {"time_period": row["time_period"], "location": row["location"]}
            for i, v in enumerate(draws):
                entry[f"sample_{i}"] = float(v)
            out_rows.append(entry)

        return pd.DataFrame(out_rows)
