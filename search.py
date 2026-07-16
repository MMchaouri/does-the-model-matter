from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from models import MODEL_SPECS, build_estimator


@dataclass
class Trial:
    params: dict
    mean_score: float
    fold_scores: list[float]


@dataclass
class SearchResult:
    trials: list[Trial]
    best_params: dict
    best_score: float


def _scoring_for(task_type: str) -> str:
    return "roc_auc" if task_type == "classification" else "r2"


def _cv_for(task_type: str, cv_folds: int, random_state: int):
    if task_type == "classification":
        return StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    return KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)


def random_search(
    model_name: str,
    task_type: str,
    X,
    y,
    n_trials: int = 40,
    cv_folds: int = 5,
    random_state: int = 0,
) -> SearchResult:
    rng = np.random.RandomState(random_state)
    spec = MODEL_SPECS[model_name]
    scoring = _scoring_for(task_type)
    cv = _cv_for(task_type, cv_folds, random_state)

    trials: list[Trial] = []
    for _ in range(n_trials):
        params = spec.sample_params(rng)
        estimator = build_estimator(model_name, task_type, params, random_state=random_state)
        fold_scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=1)
        trials.append(
            Trial(
                params=params,
                mean_score=float(np.mean(fold_scores)),
                fold_scores=[float(s) for s in fold_scores],
            )
        )

    best_trial = max(trials, key=lambda t: t.mean_score)
    return SearchResult(trials=trials, best_params=best_trial.params, best_score=best_trial.mean_score)
