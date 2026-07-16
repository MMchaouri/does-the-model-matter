from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import cross_val_score

from models import build_estimator
from search import _cv_for, _scoring_for


@dataclass
class SeedResult:
    seed: int
    mean_score: float
    fold_scores: list[float]


def seed_variance(
    model_name: str,
    task_type: str,
    X,
    y,
    params: dict,
    seeds: list[int],
    cv_folds: int = 5,
) -> list[SeedResult]:
    scoring = _scoring_for(task_type)
    results: list[SeedResult] = []
    for seed in seeds:
        cv = _cv_for(task_type, cv_folds, seed)
        estimator = build_estimator(model_name, task_type, params, random_state=seed)
        fold_scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=1)
        results.append(
            SeedResult(
                seed=seed,
                mean_score=float(np.mean(fold_scores)),
                fold_scores=[float(s) for s in fold_scores],
            )
        )
    return results
