"""Streamlit app: original disease case series vs STL-deseasonalized.

Run with:
    uv run streamlit run apps/streamlit_decomposition.py

The decomposition uses the same STL parameters that ``MSTL`` invokes
under the hood (``statsmodels.tsa.seasonal.STL`` with ``period =
season_length``), so the deseasonalized panel here is exactly what the
``mstl_arima`` trend forecaster sees as input.
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.tsa.seasonal import STL

from chap_nixtla.io_utils import detect_frequency, period_to_timestamp, to_long_panel
from chap_nixtla.paths import data_dir

DEFAULT_DATA_DIR = data_dir()
SPRAY_COLS = ["sprayed_this_season", "sprayed_last_season", "sprayed_both"]
TEMP_COLS = ["mean_temperature", "max_temperature", "min_temperature", "dewpoint_temperature"]


def list_csvs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.glob("*.csv") if p.is_file())


@st.cache_data(show_spinner=False)
def load_panel(
    csv_path: str,
) -> tuple[pd.DataFrame, str, pd.DataFrame | None, pd.DataFrame | None, list[str]]:
    df = pd.read_csv(csv_path)
    freq = detect_frequency(df)
    panel = to_long_panel(df, freq)
    panel = panel.dropna(subset=["y"])

    base = pd.DataFrame(
        {
            "unique_id": df["location"].astype(str),
            "ds": df["time_period"].apply(lambda p: period_to_timestamp(p, freq)),
        }
    )

    available_spray = [c for c in SPRAY_COLS if c in df.columns]
    spray = None
    if available_spray:
        spray = base.copy()
        for c in available_spray:
            spray[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        spray = spray.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    available_temp = [c for c in TEMP_COLS if c in df.columns]
    temps = None
    if available_temp:
        temps = base.copy()
        for c in available_temp:
            temps[c] = pd.to_numeric(df[c], errors="coerce")
        temps = temps.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    return panel, freq, spray, temps, available_temp


@st.cache_data(show_spinner=False)
def decompose_temperature(
    temps: pd.DataFrame,
    location: str,
    column: str,
    period: int,
) -> pd.DataFrame | None:
    sub = temps[temps["unique_id"] == location].sort_values("ds").reset_index(drop=True)
    sub = sub.dropna(subset=[column])
    if len(sub) < 2 * period + 1:
        return None
    y = sub[column].to_numpy(dtype=float)
    res = STL(y, period=period, robust=True).fit()
    return pd.DataFrame(
        {
            "ds": sub["ds"],
            "raw": y,
            "trend": res.trend,
            "seasonal": res.seasonal,
            "remainder": res.resid,
            "deseasonalized": res.trend + res.resid,
        }
    )


@st.cache_data(show_spinner=False)
def decompose(
    panel: pd.DataFrame,
    location: str,
    period: int,
    log_transform: bool,
) -> pd.DataFrame | None:
    sub = panel[panel["unique_id"] == location].sort_values("ds").reset_index(drop=True)
    if len(sub) < 2 * period + 1:
        return None
    y = sub["y"].clip(lower=0).to_numpy(dtype=float)
    if log_transform:
        y_fit = np.log1p(y)
    else:
        y_fit = y
    stl = STL(y_fit, period=period, robust=True)
    res = stl.fit()
    return pd.DataFrame(
        {
            "ds": sub["ds"],
            "y_raw": y,
            "y_fit": y_fit,
            "trend": res.trend,
            "seasonal": res.seasonal,
            "remainder": res.resid,
            "deseasonalized": res.trend + res.resid,
        }
    )


def line(df: pd.DataFrame, x: str, y: str, title: str, color: str = "#1f77b4") -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_line(color=color)
        .encode(x=alt.X(x, title="time"), y=alt.Y(y, title=title))
        .properties(title=title, height=240)
    )


_Y_AXIS_MIN_EXTENT = 48  # px reserved for y-axis labels so vconcat charts align


def original_with_seasonal(decomp: pd.DataFrame, log_transform: bool) -> alt.Chart:
    """Original (top) and the STL seasonal component (bottom), x-axis shared."""
    orig_label = "Original (log1p counts)" if log_transform else "Original (counts)"
    main = (
        alt.Chart(decomp)
        .mark_line(color="#1f77b4")
        .encode(
            x=alt.X("ds:T", axis=alt.Axis(title=None, labels=False, ticks=False)),
            y=alt.Y(
                "y_fit:Q",
                title=orig_label,
                axis=alt.Axis(minExtent=_Y_AXIS_MIN_EXTENT),
            ),
        )
        .properties(title=orig_label, height=240)
    )
    seasonal = (
        alt.Chart(decomp)
        .mark_line(color="#9467bd")
        .encode(
            x=alt.X("ds:T", axis=alt.Axis(title="time")),
            y=alt.Y(
                "seasonal:Q",
                title="Seasonal",
                axis=alt.Axis(minExtent=_Y_AXIS_MIN_EXTENT),
            ),
        )
        .properties(height=120)
    )
    return alt.vconcat(main, seasonal, spacing=2).resolve_scale(x="shared")


def deseason_with_spray(
    decomp: pd.DataFrame,
    spray_sub: pd.DataFrame | None,
    log_transform: bool,
    temp_decomp: pd.DataFrame | None = None,
    temp_label: str | None = None,
) -> alt.Chart:
    """Deseasonalized case line on top, optional deseasonalized temperature
    line below, then one small step-area track per spray indicator, all
    sharing the same x-axis so the time axes line up."""
    label = "Deseasonalized (log)" if log_transform else "Deseasonalized"
    main = (
        alt.Chart(decomp)
        .mark_line(color="#d62728")
        .encode(
            x=alt.X("ds:T", axis=alt.Axis(title=None, labels=False, ticks=False)),
            y=alt.Y(
                "deseasonalized:Q",
                title=label,
                axis=alt.Axis(minExtent=_Y_AXIS_MIN_EXTENT),
            ),
        )
        .properties(title=label, height=240)
    )

    charts: list[alt.Chart] = [main]

    if temp_decomp is not None and temp_label is not None:
        temp_chart = (
            alt.Chart(temp_decomp)
            .mark_line(color="#ff7f0e")
            .encode(
                x=alt.X("ds:T", axis=alt.Axis(title=None, labels=False, ticks=False)),
                y=alt.Y(
                    "deseasonalized:Q",
                    title=temp_label,
                    axis=alt.Axis(minExtent=_Y_AXIS_MIN_EXTENT),
                ),
            )
            .properties(height=120)
        )
        charts.append(temp_chart)

    if spray_sub is not None:
        cols = [c for c in SPRAY_COLS if c in spray_sub.columns]
        for i, c in enumerate(cols):
            is_last = i == len(cols) - 1
            x_axis = alt.Axis(title="time") if is_last else alt.Axis(title=None, labels=False, ticks=False)
            track = (
                alt.Chart(spray_sub)
                .mark_area(interpolate="step-after", color="#2ca02c", opacity=0.75)
                .encode(
                    x=alt.X("ds:T", axis=x_axis),
                    y=alt.Y(
                        f"{c}:Q",
                        scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(
                            values=[0, 1],
                            title=c,
                            titleLimit=180,
                            minExtent=_Y_AXIS_MIN_EXTENT,
                        ),
                    ),
                )
                .properties(height=36)
            )
            charts.append(track)

    return alt.vconcat(*charts, spacing=2).resolve_scale(x="shared")


def main() -> None:
    st.set_page_config(page_title="STL decomposition explorer", layout="wide")
    st.title("Original vs STL-deseasonalized series")

    with st.sidebar:
        st.header("Dataset")
        csvs = list_csvs(DEFAULT_DATA_DIR)
        labels = [p.name for p in csvs]
        default_idx = next(
            (i for i, lbl in enumerate(labels) if "spray" in lbl.lower()),
            0,
        )
        choice = st.selectbox(
            f"CSVs in {DEFAULT_DATA_DIR}",
            options=labels or ["(none found)"],
            index=default_idx,
        )
        manual_path = st.text_input(
            "…or path to a chap-format CSV",
            value=str(DEFAULT_DATA_DIR / choice) if csvs else "",
        )
        csv_path = manual_path or (str(DEFAULT_DATA_DIR / choice) if csvs else "")
        log_transform = st.checkbox(
            "Fit STL on log1p(y) (matches the mstl_arima training pipeline)",
            value=True,
        )

    if not csv_path or not Path(csv_path).exists():
        st.warning("Pick a CSV that exists.")
        return

    panel, freq, spray, temps, available_temp = load_panel(csv_path)
    period = 12 if freq == "MS" else 52
    st.caption(
        f"Loaded **{Path(csv_path).name}** — freq `{freq}`, "
        f"{panel['unique_id'].nunique()} locations, "
        f"{panel['ds'].nunique()} time periods, STL period={period}."
    )

    locations = sorted(panel["unique_id"].unique().tolist())

    with st.sidebar:
        st.divider()
        st.header("Temperature overlay")
        temp_col_options = ["(none)"] + (available_temp or [])
        default_temp_idx = (
            temp_col_options.index("mean_temperature")
            if "mean_temperature" in temp_col_options
            else 0
        )
        temp_col_choice = st.selectbox(
            "Deseasonalized temperature to overlay",
            options=temp_col_options,
            index=default_temp_idx,
            help="If selected, runs STL on this column and shows its deseasonalized version below the deseasonalized cases.",
        )

        st.divider()
        st.header("Location")
        view_mode = st.radio(
            "View",
            ["Single location", "All locations (grid)"],
            index=0,
        )
        if view_mode == "Single location":
            location = st.selectbox("Pick a location", options=locations, index=0)
        else:
            grid_n = st.slider(
                "How many locations to show (alphabetical)",
                min_value=1,
                max_value=min(40, len(locations)),
                value=min(8, len(locations)),
            )

    if view_mode == "Single location":
        decomp = decompose(panel, location, period, log_transform)
        if decomp is None:
            st.warning(f"Not enough data to decompose {location} at period={period}.")
            return

        left, right = st.columns(2)
        with left:
            st.altair_chart(
                original_with_seasonal(decomp, log_transform),
                use_container_width=True,
            )
        with right:
            spray_sub = None
            if spray is not None:
                ss = spray[spray["unique_id"] == location].sort_values("ds")
                if not ss.empty:
                    spray_sub = ss
            temp_decomp = None
            temp_label = None
            if temp_col_choice and temp_col_choice != "(none)" and temps is not None:
                temp_decomp = decompose_temperature(temps, location, temp_col_choice, period)
                if temp_decomp is not None:
                    temp_label = f"Deseasonalized {temp_col_choice}"
            st.altair_chart(
                deseason_with_spray(decomp, spray_sub, log_transform, temp_decomp, temp_label),
                use_container_width=True,
            )

        with st.expander("All STL components"):
            comp_long = decomp.melt(
                id_vars=["ds"],
                value_vars=["y_fit", "trend", "seasonal", "remainder"],
                var_name="component",
                value_name="value",
            )
            chart = (
                alt.Chart(comp_long)
                .mark_line()
                .encode(x="ds:T", y="value:Q", color="component:N")
                .properties(height=320)
                .facet(row="component:N")
                .resolve_scale(y="independent")
            )
            st.altair_chart(chart, use_container_width=True)
    else:
        # All-locations grid: render two columns per row (raw | deseasonalized)
        # for the first `grid_n` locations alphabetically.
        for loc in locations[:grid_n]:
            decomp = decompose(panel, loc, period, log_transform)
            if decomp is None:
                continue
            st.subheader(loc)
            left, right = st.columns(2)
            with left:
                st.altair_chart(
                    original_with_seasonal(decomp, log_transform),
                    use_container_width=True,
                )
            with right:
                spray_sub = None
                if spray is not None:
                    ss = spray[spray["unique_id"] == loc].sort_values("ds")
                    if not ss.empty:
                        spray_sub = ss
                temp_decomp = None
                temp_label = None
                if temp_col_choice and temp_col_choice != "(none)" and temps is not None:
                    temp_decomp = decompose_temperature(temps, loc, temp_col_choice, period)
                    if temp_decomp is not None:
                        temp_label = f"Deseasonalized {temp_col_choice}"
                st.altair_chart(
                    deseason_with_spray(decomp, spray_sub, log_transform, temp_decomp, temp_label),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
