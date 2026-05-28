"""NeuralForecast wrapper for chap (NHITS, DeepAR) with chtorch-style
preprocessing.

The wrapper trains pooled across all locations (NeuralForecast handles panel
input natively via ``unique_id``), then draws correlated trajectory samples
through the horizon by calling ``nf.simulate(n_paths=..., method=
"gaussian_copula")`` — the model's quantile predictions define the marginals
and a Gaussian copula reconstructs cross-step temporal correlation.

Three target choices via ``cfg.target_kind``:

- ``disease_cases``         — raw counts. Use with ``nn_distribution=
                              NegativeBinomial`` for an honest count head.
- ``log_disease_cases``     — ``log1p(cases)``, model emits Normal.
- ``incidence_rate_log1p``  — ``log1p(cases / population * 1000)`` (chtorch's
                              IncidenceRateTransform). Puts all districts on a
                              per-capita scale that's directly comparable.
                              Reconstructs counts at sample time via
                              ``expm1(s) * pop / 1000`` and optionally Poisson
                              re-samples to restore count discreteness.

Other knobs mirroring chtorch:

- ``use_population``        — pass ``log_population`` as ``stat_exog``.
- ``use_fourier``           — add deterministic ``sin_year, cos_year`` as
                              historical exog.
- ``additional_covariates`` — extra ``hist_exog`` columns from the historic
                              CSV (typically ``[rainfall, mean_temperature]``).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from chap_nixtla.config import ModelConfig
from chap_nixtla.io_utils import (
    add_fourier,
    detect_frequency,
    period_to_timestamp,
    smooth_population_series,
    to_panel_with_covariates,
)

logger = logging.getLogger(__name__)

INCIDENCE_SCALE = 1000.0


def _season_length(cfg: ModelConfig, freq: str) -> int:
    return cfg.season_length_weekly if freq.startswith("W") else cfg.season_length_monthly


def _build_model(
    cfg: ModelConfig,
    h: int,
    season_length: int,
    hist_exog_list: list[str] | None,
    futr_exog_list: list[str] | None,
    stat_exog_list: list[str] | None,
):
    from neuralforecast.losses.pytorch import DistributionLoss
    from neuralforecast.models import DeepAR, NHITS

    input_size = max(cfg.nn_input_size_mult * season_length, 12)
    loss = DistributionLoss(distribution=cfg.nn_distribution, level=[80])
    trainer_kwargs = {
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "logger": False,
        "accelerator": "cpu",
    }
    common = dict(
        h=h,
        input_size=input_size,
        max_steps=cfg.nn_max_steps,
        batch_size=cfg.nn_batch_size,
        random_seed=cfg.random_seed,
        loss=loss,
        scaler_type="standard",
        learning_rate=cfg.learning_rate,
        early_stop_patience_steps=cfg.early_stop_patience_steps,
        stat_exog_list=stat_exog_list or None,
        futr_exog_list=futr_exog_list or None,
    )
    if cfg.model_class == "nhits":
        return NHITS(**common, **trainer_kwargs, hist_exog_list=hist_exog_list or None)
    if cfg.model_class == "deepar":
        # DeepAR in this NeuralForecast version does not accept hist_exog.
        if hist_exog_list:
            logger.info("DeepAR ignores hist_exog_list=%s (not supported)", hist_exog_list)
        return DeepAR(**common, **trainer_kwargs)
    raise ValueError(f"Unknown NN model_class: {cfg.model_class}")


def _apply_target_transform(panel: pd.DataFrame, cfg: ModelConfig, pop_lookup: pd.Series | None) -> pd.DataFrame:
    panel = panel.copy()
    panel["y"] = panel["y"].clip(lower=0)
    if cfg.target_kind == "log_disease_cases":
        panel["y"] = np.log1p(panel["y"])
    elif cfg.target_kind == "incidence_rate_log1p":
        if pop_lookup is None:
            raise ValueError("incidence_rate_log1p target requires a population column")
        pop_series = panel["unique_id"].map(pop_lookup).astype(float).clip(lower=1.0)
        panel["y"] = np.log1p(panel["y"] / pop_series * INCIDENCE_SCALE)
    return panel


def _invert_samples(values: np.ndarray, cfg: ModelConfig, pop: float | None) -> np.ndarray:
    if cfg.target_kind == "log_disease_cases":
        values = np.expm1(values)
    elif cfg.target_kind == "incidence_rate_log1p":
        if pop is None:
            raise ValueError("incidence_rate_log1p inversion requires per-series population")
        values = np.expm1(values) * pop / INCIDENCE_SCALE
    return np.clip(values, a_min=0.0, a_max=None)


class NeuralModel:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def predict(self, historic_df: pd.DataFrame, future_df: pd.DataFrame) -> pd.DataFrame:
        from neuralforecast import NeuralForecast

        cfg = self.cfg
        rng = np.random.default_rng(cfg.random_seed)

        # incidence/log targets are inherently Gaussian-friendly; force Normal head.
        if cfg.target_kind != "disease_cases" and cfg.nn_distribution.lower().startswith("neg"):
            logger.info(
                "target_kind=%s overrides nn_distribution from %s to Normal",
                cfg.target_kind, cfg.nn_distribution,
            )
            cfg.nn_distribution = "Normal"

        freq = detect_frequency(historic_df)
        season_length = _season_length(cfg, freq)

        panel, hist_exog, futr_exog = to_panel_with_covariates(
            historic_df,
            freq,
            additional_covariates=cfg.additional_covariates,
            use_fourier=cfg.use_fourier,
        )
        panel = panel.dropna(subset=["y"])

        pop_lookup: pd.Series | None = None
        static_df: pd.DataFrame | None = None
        stat_exog_list: list[str] = []
        if "population" in historic_df.columns:
            pop_lookup = smooth_population_series(historic_df)
            if cfg.use_population:
                static_df = pd.DataFrame(
                    {
                        "unique_id": pop_lookup.index.astype(str),
                        "log_population": np.log(pop_lookup.clip(lower=1.0).to_numpy()),
                    }
                )
                stat_exog_list = ["log_population"]

        panel = _apply_target_transform(panel, cfg, pop_lookup)

        h = int(future_df.groupby("location").size().max())
        model = _build_model(
            cfg, h, season_length,
            hist_exog or None,
            futr_exog or None,
            stat_exog_list or None,
        )
        nf = NeuralForecast(models=[model], freq=freq)
        nf.fit(df=panel, static_df=static_df)

        futr_df = None
        if futr_exog:
            # Build futr_df aligned with the trained panel: one block of h rows
            # per unique_id starting at each series' last ds + one step.
            offset = pd.tseries.frequencies.to_offset(freq)
            last_ds = panel.groupby("unique_id")["ds"].max()
            blocks = []
            for uid, last in last_ds.items():
                rng = pd.date_range(start=last + offset, periods=h, freq=freq)
                blocks.append(pd.DataFrame({"unique_id": uid, "ds": rng}))
            futr_df = pd.concat(blocks, ignore_index=True)
            futr_df = add_fourier(futr_df, freq)[["unique_id", "ds"] + futr_exog]

        sims = nf.simulate(
            n_paths=cfg.n_samples,
            method="gaussian_copula",
            seed=cfg.random_seed,
            futr_df=futr_df,
        )
        model_col = type(model).__name__

        sims["unique_id"] = sims["unique_id"].astype(str)
        wide = sims.pivot_table(
            index=["unique_id", "ds"],
            columns="sample_id",
            values=model_col,
            aggfunc="first",
        )
        wide = wide.reindex(columns=sorted(wide.columns))

        future = future_df.copy()
        future["unique_id"] = future["location"].astype(str)
        future["ds"] = future["time_period"].apply(lambda p: period_to_timestamp(p, freq))

        n_samples = cfg.n_samples
        fallback_mean = float(pd.to_numeric(historic_df["disease_cases"], errors="coerce").mean())

        out_rows = []
        for _, row in future.iterrows():
            key = (row["unique_id"], row["ds"])
            pop = float(pop_lookup[row["unique_id"]]) if pop_lookup is not None and row["unique_id"] in pop_lookup.index else None
            if key in wide.index:
                draws = wide.loc[key].to_numpy(dtype=float)
                draws = _invert_samples(draws, cfg, pop)
                if cfg.discretize_samples:
                    draws = rng.poisson(np.maximum(draws, 0.0)).astype(float)
                if draws.size != n_samples:
                    if draws.size > n_samples:
                        draws = draws[:n_samples]
                    else:
                        pad = np.full(n_samples - draws.size, float(draws.mean()))
                        draws = np.concatenate([draws, pad])
            else:
                logger.warning("No simulation for %s; falling back to historic mean", key)
                draws = np.full(n_samples, max(0.0, fallback_mean))

            entry = {"time_period": row["time_period"], "location": row["location"]}
            for i, v in enumerate(draws):
                entry[f"sample_{i}"] = float(v)
            out_rows.append(entry)

        return pd.DataFrame(out_rows)
