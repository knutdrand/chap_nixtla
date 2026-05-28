from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

TargetKind = Literal["disease_cases", "log_disease_cases", "incidence_rate_log1p"]

ModelClass = Literal[
    "auto_arima",
    "auto_ets",
    "auto_theta",
    "auto_ces",
    "mstl_arima",
    "seasonal_naive",
    "nhits",
    "deepar",
]

NN_MODEL_CLASSES = {"nhits", "deepar"}


@dataclass
class ModelConfig:
    model_class: ModelClass = "auto_arima"
    n_samples: int = 100
    log_transform: bool = True
    season_length_monthly: int = 12
    season_length_weekly: int = 52
    random_seed: int = 42
    # StatsForecast / AutoARIMA-specific
    arima_approximation: bool = False
    arima_stepwise: bool = True
    # NeuralForecast-specific
    nn_max_steps: int = 300
    nn_batch_size: int = 32
    nn_input_size_mult: int = 2  # input_size = nn_input_size_mult * season_length
    nn_distribution: str = "Normal"  # "Normal" or "NegativeBinomial"
    # chtorch-style preprocessing
    target_kind: TargetKind = "disease_cases"
    use_population: bool = False
    use_fourier: bool = False
    additional_covariates: list[str] = field(default_factory=list)  # e.g. ["rainfall", "mean_temperature"]
    discretize_samples: bool = False
    weight_decay: float = 1e-6
    learning_rate: float = 1e-3
    early_stop_patience_steps: int = -1

    @classmethod
    def from_user_options(cls, opts: dict) -> "ModelConfig":
        known = {f.name for f in field_list(cls)}
        filtered = {k: v for k, v in (opts or {}).items() if k in known}
        return cls(**filtered)


def field_list(cls):
    return field_list_cache.setdefault(cls, list(cls.__dataclass_fields__.values()))


field_list_cache: dict = {}
