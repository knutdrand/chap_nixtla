"""Small hyperparameter sweep for chap_nixtla.

Iterates over a list of model configurations, runs `chap eval` for each
(with MLflow tracking), reads the produced NetCDF, computes log-CRPS,
and prints a ranking.

Usage:
    uv run python scripts/hpo.py [DATASET_CSV] [N_SPLITS] [N_PERIODS]

Defaults to the chap-core laos_subset.csv.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import xarray as xr
import yaml

from scripts.log_crps import log_crps_from_dataset  # type: ignore

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "/Users/knutdr/Sources/chap-core/example_data/laos_subset.csv"

# Sweep: model class first, then a small AutoARIMA-specific grid.
SWEEPS: list[tuple[str, dict]] = [
    ("auto_arima_default", {"model_class": "auto_arima", "log_transform": True}),
    ("auto_arima_nolog", {"model_class": "auto_arima", "log_transform": False}),
    ("auto_arima_full_search", {
        "model_class": "auto_arima",
        "log_transform": True,
        "arima_stepwise": False,
        "arima_approximation": False,
    }),
    ("auto_ets", {"model_class": "auto_ets", "log_transform": True}),
    ("auto_theta", {"model_class": "auto_theta", "log_transform": True}),
    ("auto_ces", {"model_class": "auto_ces", "log_transform": True}),
    ("mstl_arima", {"model_class": "mstl_arima", "log_transform": True}),
    ("seasonal_naive", {"model_class": "seasonal_naive", "log_transform": True}),
]


def write_config(name: str, opts: dict) -> Path:
    path = REPO / "configurations" / "hpo" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"user_option_values": opts}))
    return path


def run_eval(
    dataset_csv: str,
    config_path: Path,
    out_nc: Path,
    n_splits: int,
    n_periods: int,
) -> tuple[bool, float]:
    cmd = [
        "chap", "eval", str(REPO), dataset_csv, str(out_nc),
        "--model-configuration-yaml", str(config_path),
        "--run-config.track",
        "--backtest-params.n-splits", str(n_splits),
        "--backtest-params.n-periods", str(n_periods),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        sys.stderr.write(f"\n[FAIL] {config_path.name}\n{proc.stderr[-2000:]}\n")
        return False, elapsed
    return True, elapsed


def main() -> None:
    dataset = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET
    n_splits = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    n_periods = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    print(f"dataset={dataset}  n_splits={n_splits}  n_periods={n_periods}")
    print(f"MLFLOW_TRACKING_URI={os.environ.get('MLFLOW_TRACKING_URI', '<unset>')}")

    out_dir = REPO / "hpo_runs"
    out_dir.mkdir(exist_ok=True)

    rows = []
    for name, opts in SWEEPS:
        cfg = write_config(name, opts)
        out_nc = out_dir / f"{name}.nc"
        print(f"\n=== {name} -> {out_nc.name} ===")
        ok, elapsed = run_eval(dataset, cfg, out_nc, n_splits, n_periods)
        if not ok or not out_nc.exists():
            rows.append({"name": name, "log_crps_mean": float("nan"), "elapsed_s": elapsed, "ok": False})
            continue
        ds = xr.open_dataset(out_nc)
        score = log_crps_from_dataset(ds)
        score.update({"name": name, "elapsed_s": elapsed, "ok": True})
        rows.append(score)
        print(json.dumps(score, indent=2))

    rows.sort(key=lambda r: (not r["ok"], r.get("log_crps_mean", float("inf"))))
    print("\n=== HPO ranking (lower log_crps_mean is better) ===")
    print(f"{'name':<28} {'log_crps_mean':>14} {'log_crps_median':>16} {'elapsed_s':>10}")
    for r in rows:
        print(
            f"{r['name']:<28} "
            f"{r.get('log_crps_mean', float('nan')):>14.4f} "
            f"{r.get('log_crps_median', float('nan')):>16.4f} "
            f"{r.get('elapsed_s', float('nan')):>10.1f}"
        )

    (REPO / "hpo_runs" / "summary.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
