"""Streamlit app: pooled within-FE OLS of deseasonalized malaria cases on
spray indicators, temperature lags and rainfall lags, with sector-clustered
SEs. Mirrors ``scripts/spray_panel_regression.py`` and reuses its
functions, so the numbers here are exactly the ones the CLI prints.

Run with:
    uv run streamlit run apps/streamlit_spray_regression.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit prepends the script's directory (apps/) to sys.path but not the
# project root, so ``import scripts.*`` fails out of the box.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from chap_nixtla.paths import data_dir
from scripts.spray_panel_regression import (
    DEFAULT_CSV,
    DEFAULT_MAX_LAG,
    DEFAULT_RAIN_COL,
    DEFAULT_TEMP_COL,
    SPRAY_COLS,
    build_panel,
    fit_panel_model,
    lagged_names,
)

DATA_DIR = data_dir()
TEMP_OPTIONS = ["mean_temperature", "max_temperature", "min_temperature", "dewpoint_temperature"]
RAIN_OPTIONS = ["rainfall_chirps", "rainfall_era5", "rainfall_iri"]


@st.cache_data(show_spinner="Decomposing each sector with STL …")
def cached_build_panel(csv_path: str, temp_col: str, rain_col: str, max_lag: int) -> pd.DataFrame:
    return build_panel(Path(csv_path), temp_col=temp_col, rain_col=rain_col, max_lag=max_lag)


@st.cache_data(show_spinner=False)
def cached_fit(
    panel_id: tuple,
    panel: pd.DataFrame,
    temp_regressors: tuple[str, ...],
    rain_regressors: tuple[str, ...],
    standardize: bool,
):
    model, regressors, sds = fit_panel_model(
        panel, list(temp_regressors), list(rain_regressors), standardize=standardize,
    )
    coef = pd.DataFrame(
        {
            "covariate": regressors,
            "coef": model.params,
            "cluster_se": model.bse,
            "t": model.tvalues,
            "p": model.pvalues,
            "ci_lo": model.conf_int()[:, 0],
            "ci_hi": model.conf_int()[:, 1],
        }
    )
    return coef, regressors, sds, float(model.rsquared), int(model.nobs)


def list_csvs(directory: Path) -> list[Path]:
    return sorted(p for p in directory.glob("*.csv") if p.is_file())


def coef_group(name: str) -> str:
    if name == "lag1":
        return "lag"
    if name in SPRAY_COLS:
        return "spray"
    if name.startswith("deseasonalized_temp"):
        return "temperature"
    if name.startswith("deseasonalized_rain"):
        return "rainfall"
    return "other"


def make_coef_chart(coef: pd.DataFrame, exclude_lag1: bool) -> alt.Chart:
    df = coef.copy()
    df["group"] = df["covariate"].apply(coef_group)
    if exclude_lag1:
        df = df[df["covariate"] != "lag1"]
    base = alt.Chart(df).encode(
        y=alt.Y(
            "covariate:N",
            sort=df["covariate"].tolist(),
            title=None,
            axis=alt.Axis(labelLimit=240),
        ),
        color=alt.Color("group:N", scale=alt.Scale(scheme="set2"), legend=alt.Legend(title="group")),
    )
    bars = base.mark_bar().encode(x=alt.X("coef:Q", title="β (effect on deseasonalized log-cases)"))
    errorbars = base.mark_errorbar(color="black").encode(
        x=alt.X("ci_lo:Q", title=None),
        x2="ci_hi:Q",
    )
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#444", strokeDash=[3, 3]).encode(x="x:Q")
    return (rule + bars + errorbars).properties(height=24 * len(df))


def main() -> None:
    st.set_page_config(page_title="Spray panel regression", layout="wide")
    st.title("Pooled within-FE regression — spray, temperature, rainfall")
    st.caption(
        "STL deseasonalizes each sector's log1p(disease_cases). The deseasonalized "
        "series is then regressed on spray indicators plus lagged temperature and "
        "rainfall anomalies, with sector fixed effects and sector-clustered standard "
        "errors. Continuous weather covariates are standardized by their within-sector SD."
    )

    with st.sidebar:
        st.header("Dataset")
        csvs = list_csvs(DATA_DIR)
        labels = [p.name for p in csvs]
        default_idx = next((i for i, l in enumerate(labels) if "spray" in l.lower()), 0)
        choice = st.selectbox(f"CSV in {DATA_DIR}", options=labels or ["(none)"], index=default_idx)
        csv_path = str(DATA_DIR / choice) if csvs else ""

        st.header("Covariates")
        temp_col = st.selectbox(
            "Temperature column",
            options=TEMP_OPTIONS,
            index=TEMP_OPTIONS.index(DEFAULT_TEMP_COL),
        )
        rain_col = st.selectbox(
            "Rainfall column",
            options=RAIN_OPTIONS,
            index=RAIN_OPTIONS.index(DEFAULT_RAIN_COL),
        )
        max_lag = st.slider("Max weather lag (months)", min_value=0, max_value=6, value=DEFAULT_MAX_LAG)
        standardize = st.checkbox("Standardize continuous covariates (per 1 SD)", value=True)
        exclude_lag1 = st.checkbox("Hide lag1 (case persistence) in the plot", value=True)

    if not csv_path or not Path(csv_path).exists():
        st.error("Pick a CSV that exists.")
        return

    panel = cached_build_panel(csv_path, temp_col, rain_col, max_lag)

    temp_regs = lagged_names("temp", max_lag) if "deseasonalized_temp" in panel.columns else []
    rain_regs = lagged_names("rain", max_lag) if "deseasonalized_rain" in panel.columns else []

    coef, regressors, sds, r2, nobs = cached_fit(
        panel_id=(csv_path, temp_col, rain_col, max_lag, standardize),
        panel=panel,
        temp_regressors=tuple(temp_regs),
        rain_regressors=tuple(rain_regs),
        standardize=standardize,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Observations", f"{nobs:,}")
    c2.metric("Sectors", f"{panel['unique_id'].nunique():,}")
    c3.metric("Within-R²", f"{r2:.3f}")

    st.subheader("Coefficients (β, 95 % cluster-robust CI)")
    st.altair_chart(make_coef_chart(coef, exclude_lag1=exclude_lag1), use_container_width=True)

    with st.expander("Full coefficient table", expanded=True):
        readable = coef.copy()
        readable["%Δ cases"] = (np.exp(readable["coef"]) - 1) * 100
        readable["sig"] = np.where(readable["p"] < 0.05, "✓", "")
        st.dataframe(
            readable[["covariate", "coef", "cluster_se", "t", "p", "ci_lo", "ci_hi", "%Δ cases", "sig"]]
            .round({"coef": 5, "cluster_se": 5, "t": 2, "p": 4, "ci_lo": 5, "ci_hi": 5, "%Δ cases": 3}),
            hide_index=True,
            use_container_width=True,
        )

    cumulative_rows = []
    for label, group_cols, unit in [
        ("temperature", temp_regs, "+1 SD anomaly" if standardize else f"1 °C of {temp_col}"),
        ("rainfall",    rain_regs, "+1 SD anomaly" if standardize else f"1 mm of {rain_col}"),
    ]:
        if not group_cols:
            continue
        idx = [regressors.index(c) for c in group_cols]
        cum = float(coef["coef"].iloc[idx].sum())
        pct = (np.exp(cum) - 1) * 100
        cumulative_rows.append(
            {"covariate group": label, "β_cum (lags 0..%d)" % max_lag: cum, "% cases per " + unit: pct}
        )
    if cumulative_rows:
        st.subheader("Cumulative weather effects (sum across lags)")
        st.dataframe(pd.DataFrame(cumulative_rows).round(4), hide_index=True, use_container_width=True)

    spray_idx = [regressors.index(c) for c in SPRAY_COLS if c in regressors]
    if {"sprayed_this_season", "sprayed_last_season", "sprayed_both"}.issubset(set(regressors)):
        cum_spray = float(coef["coef"].iloc[spray_idx].sum())
        pct_spray = (np.exp(cum_spray) - 1) * 100
        st.info(
            f"**Spraying both seasons (this + last + interaction):** "
            f"β = {cum_spray:+.4f}  →  ≈ **{pct_spray:+.2f} %** change in deseasonalized cases "
            f"(vs no spraying in either season)."
        )

    if standardize and sds:
        with st.expander("Standardization (within-sector SD used to rescale)"):
            sd_rows = []
            for c, s in sds.items():
                unit = "°C" if c.startswith("deseasonalized_temp") else "mm"
                sd_rows.append({"covariate": c, "1 SD =": f"{s:.4f} {unit}"})
            st.dataframe(pd.DataFrame(sd_rows), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
