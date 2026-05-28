# chap_nixtla

Chap-compatible, uv-managed MLproject that wraps the
[Nixtla StatsForecast](https://nixtla.github.io/statsforecast/) family.

## Why StatsForecast (and not NeuralForecast / MLForecast)?

The data this is built for is **small, noisy, and highly seasonal**, and the
future covariates chap provides are simple seasonal projections — we should
not lean on them. Those constraints rule out most NeuralForecast /
MLForecast models, which either need a lot of data or get most of their lift
from informative future exogenous features.

StatsForecast's classical / state-space models are a natural fit: they need
no future covariates, they capture seasonality internally, they're cheap to
refit per backtest split, and they produce parametric prediction intervals
that we can sample from for chap's required `sample_0..sample_N` output.

The primary model class is **AutoARIMA(seasonal=True)** because seasonal
ARIMA handles seasonal differencing automatically and is the most robust
default on this kind of data. Other candidates exposed via
`model_class` (and explored by the HPO):

- `auto_arima` (default)
- `auto_ets`
- `auto_theta`
- `auto_ces`
- `mstl_arima` — MSTL decomposition + AutoARIMA trend
- `seasonal_naive` — baseline

## Layout

```
chap_nixtla/
├── MLproject            # train / predict entry points + user_options schema
├── pyproject.toml       # uv environment
├── main.py              # CLI: `train`, `predict`
├── chap_nixtla/
│   ├── config.py        # ModelConfig dataclass
│   ├── io_utils.py      # frequency detection + period parsing
│   └── model.py         # StatsForecast wrapper + sample generation
├── configurations/      # ready-to-pass `--model-configuration-yaml` files
└── scripts/
    ├── hpo.py           # small sweep: chap eval per config -> log-CRPS
    └── log_crps.py      # compute log-CRPS from a chap eval NetCDF
```

## Setup

```bash
uv venv --python 3.11
uv sync
```

### Point the tooling at your dataset folder

All scripts and Streamlit apps resolve the chap-format CSV directory via
`chap_nixtla.paths.data_dir()`, which looks (in order) at:

1. `$CHAP_DATA_DIR` — set this to wherever you keep the CSVs:
   ```bash
   export CHAP_DATA_DIR=/path/to/your/chap-csvs
   ```
2. `./data` inside this repo (drop or symlink CSVs there).
3. `/Users/knutdr/Data/CH` — the original author's fallback.

The CSV *file names* used as defaults (`chap_LAO_admin1_monthly-3.csv`,
`chap_VNM_admin1_monthly.csv`, `chap_data_level5_with_spray.csv`) are
hard-coded in `scripts/eval_datasets.py` and `scripts/spray_panel_regression.py`
— rename if your copies differ.

## Running locally

```bash
# Sanity check (uses the model's own uv environment)
chap sanity-check-model . --dataset-path PATH/TO/dataset.csv

# Evaluation, tracked to MLflow per ~/.zshrc (MLFLOW_TRACKING_URI)
chap eval . PATH/TO/dataset.csv eval.nc \
    --model-configuration-yaml configurations/auto_arima.yaml \
    --run-config.track \
    --backtest-params.n-splits 5 \
    --backtest-params.n-periods 3
```

## Hyperparameter sweep

```bash
uv run python -m scripts.hpo            # uses laos_subset.csv by default
uv run python -m scripts.hpo PATH.csv 5 3
```

Each config is run through `chap eval --run-config.track` (so MLflow gets
every run), and the resulting NetCDF is scored with **log-CRPS** —
i.e. the sample-form CRPS computed on `log1p(disease_cases)`, which is the
preferred scoring rule for the skewed count data at hand.
