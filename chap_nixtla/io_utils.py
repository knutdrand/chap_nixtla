from __future__ import annotations

import numpy as np
import pandas as pd


def detect_frequency(df: pd.DataFrame) -> str:
    """Return 'MS' for monthly data or 'W-MON' for weekly data.

    Uses the format of the `time_period` column. Chap uses `YYYY-MM` for
    monthly and `YYYY-Wnn` for weekly.
    """
    sample = str(df["time_period"].iloc[0])
    lower = sample.lower()
    if "w" in lower:
        return "W-MON"
    if "/" in sample:
        return "W-MON"
    parts = sample.split("-")
    if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) > 12:
        return "W-MON"
    return "MS"


def period_to_timestamp(period: str, freq: str) -> pd.Timestamp:
    s = str(period)
    if freq == "MS":
        return pd.to_datetime(s + "-01")
    # Weekly. Two accepted formats: "YYYY-Www" and "YYYY-MM-DD/YYYY-MM-DD".
    if "/" in s:
        return pd.to_datetime(s.split("/")[0])
    if "w" in s.lower():
        year, week = s.lower().split("-w")
        return pd.to_datetime(f"{year}-W{int(week):02d}-1", format="%G-W%V-%u")
    return pd.to_datetime(s)


def to_long_panel(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Return a StatsForecast-style panel: columns unique_id, ds, y."""
    out = pd.DataFrame(
        {
            "unique_id": df["location"].astype(str),
            "ds": df["time_period"].apply(lambda p: period_to_timestamp(p, freq)),
            "y": pd.to_numeric(df["disease_cases"], errors="coerce"),
        }
    )
    out = out.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    return out


def add_fourier(panel: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Add ``sin_year, cos_year`` columns inferred from ``ds`` (deterministic)."""
    panel = panel.copy()
    month_or_week = panel["ds"].dt.month if freq == "MS" else panel["ds"].dt.isocalendar().week
    period = 12.0 if freq == "MS" else 52.0
    theta = 2.0 * np.pi * (month_or_week.astype(float) / period)
    panel["sin_year"] = np.sin(theta)
    panel["cos_year"] = np.cos(theta)
    return panel


def to_panel_with_covariates(
    df: pd.DataFrame,
    freq: str,
    additional_covariates: list[str],
    use_fourier: bool,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return ``(panel, hist_exog_list, futr_exog_list)``.

    - ``hist_exog_list`` contains columns from ``additional_covariates`` that
      exist in ``df`` (real historical measurements; no future available).
    - ``futr_exog_list`` contains deterministic-in-time features such as
      Fourier seasonals — safe to extend into the forecast horizon.
    """
    panel = to_long_panel(df, freq)
    hist_exog: list[str] = []
    extras = {}
    for col in additional_covariates:
        if col in df.columns:
            extras[col] = pd.to_numeric(df[col], errors="coerce")
            hist_exog.append(col)
    if extras:
        side = pd.DataFrame(extras)
        side["unique_id"] = df["location"].astype(str)
        side["ds"] = df["time_period"].apply(lambda p: period_to_timestamp(p, freq))
        panel = panel.merge(side, on=["unique_id", "ds"], how="left")

    futr_exog: list[str] = []
    if use_fourier:
        panel = add_fourier(panel, freq)
        futr_exog = ["sin_year", "cos_year"]

    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True), hist_exog, futr_exog


def smooth_population_series(df: pd.DataFrame) -> pd.Series:
    """Return one population value per location (median over time)."""
    return (
        df.assign(_pop=pd.to_numeric(df["population"], errors="coerce"))
        .groupby(df["location"].astype(str))["_pop"]
        .median()
    )
