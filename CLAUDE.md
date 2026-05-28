# chap_nixtla

## Task

Create a chap-compatible, uv-managed MLproject model for the Nixtla
framework, and investigate which model class is most compatible with the
dataset.

In prioritized order:

1. Build the chap-compatible MLproject (uv-managed).
2. Investigate which Nixtla model class is most compatible with the dataset.
3. Do a small hyperparameter optimization of the selected model class.
4. Run `chap eval` with tracking for evaluation.

## Data

Chap-compatible CSV directory is resolved via
`chap_nixtla.paths.data_dir()`:

1. `$CHAP_DATA_DIR` (env var)  — preferred for collaborators
2. `./data` inside the repo
3. `/Users/knutdr/Data/CH/` — local default for this machine

Current local copies live at `/Users/knutdr/Data/CH/`:

- `chap_LAO_admin1_monthly-3.csv`
- `chap_VNM_admin1_monthly.csv`
- `chap_data_level5_with_spray.csv`

Use these as the `DATASET_CSV` argument to `chap eval` and `scripts/hpo.py`.

## Constraints / guidance

- The future covariates provided by chap are simple seasonal projections,
  so prefer models that do **not** require future covariates, or that can
  forecast them itself.
- The amount of data is in general **small and noisy, highly seasonal**.
- Use **log-CRPS** as the main metric for evaluating.
- Always pass `--run-config.track` when running `chap eval` so the run is
  recorded to MLflow (see global `~/.claude/CLAUDE.md` for MLflow setup).
