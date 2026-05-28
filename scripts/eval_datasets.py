"""Evaluate the top HPO model configs on the LAO and VNM datasets.

Runs `chap eval --run-config.track` for each (dataset, config), then scores
the produced NetCDF with log-CRPS and prints a ranking table.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import xarray as xr

from chap_nixtla.paths import data_dir
from scripts.log_crps import log_crps_from_dataset  # type: ignore

REPO = Path(__file__).resolve().parents[1]
DATA = data_dir()

DATASETS = {
    "LAO": DATA / "chap_LAO_admin1_monthly-3.csv",
    "VNM": DATA / "chap_VNM_admin1_monthly.csv",
}

# Top StatsForecast configs from the laos_subset HPO sweep + NN candidates.
CONFIGS = {
    "auto_arima": REPO / "configurations" / "auto_arima.yaml",
    "auto_arima_best": REPO / "configurations" / "auto_arima_best.yaml",
    "mstl_arima": REPO / "configurations" / "mstl_arima.yaml",
    "nhits": REPO / "configurations" / "nhits.yaml",
    "deepar": REPO / "configurations" / "deepar.yaml",
    "nhits_incidence": REPO / "configurations" / "nhits_incidence.yaml",
    "deepar_incidence": REPO / "configurations" / "deepar_incidence.yaml",
}

N_SPLITS = 5
N_PERIODS = 3


def run_eval(dataset_csv: Path, cfg: Path, out_nc: Path) -> tuple[bool, float, str]:
    cmd = [
        "chap", "eval", str(REPO), str(dataset_csv), str(out_nc),
        "--model-configuration-yaml", str(cfg),
        "--run-config.track",
        "--backtest-params.n-splits", str(N_SPLITS),
        "--backtest-params.n-periods", str(N_PERIODS),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        return False, elapsed, proc.stderr[-2000:]
    return True, elapsed, ""


def main() -> None:
    out_dir = REPO / "dataset_eval_runs"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for ds_name, ds_csv in DATASETS.items():
        for cfg_name, cfg_path in CONFIGS.items():
            tag = f"{ds_name}__{cfg_name}"
            out_nc = out_dir / f"{tag}.nc"
            if out_nc.exists():
                print(f"\n=== {tag} (skip: nc exists) ===", flush=True)
                elapsed = 0.0
                ok = True
            else:
                print(f"\n=== {tag} ===", flush=True)
                ok, elapsed, err = run_eval(ds_csv, cfg_path, out_nc)
                if not ok or not out_nc.exists():
                    print(f"[FAIL] {tag}\n{err}", flush=True)
                    rows.append({"dataset": ds_name, "config": cfg_name, "ok": False, "elapsed_s": elapsed})
                    continue
            ds = xr.open_dataset(out_nc)
            score = log_crps_from_dataset(ds)
            score.update({"dataset": ds_name, "config": cfg_name, "ok": True, "elapsed_s": elapsed})
            rows.append(score)
            print(json.dumps(score, indent=2), flush=True)

    (out_dir / "summary.json").write_text(json.dumps(rows, indent=2))

    print("\n=== Ranking (lower log_crps_mean better) ===")
    print(f"{'dataset':<6} {'config':<18} {'log_crps_mean':>14} {'log_crps_median':>16} {'n':>5} {'sec':>7}")
    for r in sorted(rows, key=lambda r: (r['dataset'], r.get('log_crps_mean', float('inf')))):
        print(
            f"{r['dataset']:<6} {r['config']:<18} "
            f"{r.get('log_crps_mean', float('nan')):>14.4f} "
            f"{r.get('log_crps_median', float('nan')):>16.4f} "
            f"{r.get('n_scored', 0):>5d} "
            f"{r.get('elapsed_s', float('nan')):>7.1f}"
        )


if __name__ == "__main__":
    main()
