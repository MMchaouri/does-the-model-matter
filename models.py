from dataclasses import dataclass
from typing import Callable

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor


@dataclass
class ModelSpec:
    name: str
    classifier_cls: type
    regressor_cls: type
    sample_params: Callable[[np.random.RandomState], dict]


def _log_uniform(rng: np.random.RandomState, low: float, high: float) -> float:
    return float(10 ** rng.uniform(np.log10(low), np.log10(high)))


def _xgb_sample(rng: np.random.RandomState) -> dict:
    return {
        "max_depth": int(rng.randint(3, 11)),
        "learning_rate": _log_uniform(rng, 0.01, 0.3),
        "n_estimators": int(rng.randint(50, 501)),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.5, 1.0)),
    }


def _lgbm_sample(rng: np.random.RandomState) -> dict:
    return {
        "num_leaves": int(rng.randint(15, 256)),
        "learning_rate": _log_uniform(rng, 0.01, 0.3),
        "n_estimators": int(rng.randint(50, 501)),
        "min_child_samples": int(rng.randint(5, 101)),
    }


def _rf_sample(rng: np.random.RandomState) -> dict:
    max_features_choices = ["sqrt", "log2", 0.3, 0.5, 0.7, 1.0]
    max_depth = None if rng.random() < 0.2 else int(rng.randint(3, 31))
    return {
        "n_estimators": int(rng.randint(50, 501)),
        "max_depth": max_depth,
        "min_samples_leaf": int(rng.randint(1, 21)),
        "max_features": max_features_choices[rng.randint(0, len(max_features_choices))],
    }


MODEL_SPECS: dict[str, ModelSpec] = {
    "xgboost": ModelSpec("xgboost", XGBClassifier, XGBRegressor, _xgb_sample),
    "lightgbm": ModelSpec("lightgbm", LGBMClassifier, LGBMRegressor, _lgbm_sample),
    "random_forest": ModelSpec("random_forest", RandomForestClassifier, RandomForestRegressor, _rf_sample),
}


def build_estimator(model_name: str, task_type: str, params: dict, random_state: int) -> BaseEstimator:
    spec = MODEL_SPECS[model_name]
    cls = spec.classifier_cls if task_type == "classification" else spec.regressor_cls
    kwargs = dict(params)
    kwargs["random_state"] = random_state
    if model_name == "xgboost":
        kwargs["n_jobs"] = -1
        kwargs["eval_metric"] = "logloss" if task_type == "classification" else "rmse"
    elif model_name == "lightgbm":
        kwargs["n_jobs"] = -1
        kwargs["verbose"] = -1
    elif model_name == "random_forest":
        kwargs["n_jobs"] = -1
    return cls(**kwargs)
