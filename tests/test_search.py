import numpy as np
from sklearn.datasets import make_classification, make_regression

from search import random_search


def test_random_search_classification_returns_expected_trial_count():
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    result = random_search("random_forest", "classification", X, y, n_trials=3, cv_folds=3, random_state=0)
    assert len(result.trials) == 3
    for trial in result.trials:
        assert len(trial.fold_scores) == 3
        assert trial.mean_score == np.mean(trial.fold_scores)


def test_random_search_best_score_is_max_of_trials():
    X, y = make_classification(n_samples=100, n_features=5, random_state=1)
    result = random_search("random_forest", "classification", X, y, n_trials=5, cv_folds=3, random_state=1)
    assert result.best_score == max(t.mean_score for t in result.trials)
    best_trial = max(result.trials, key=lambda t: t.mean_score)
    assert result.best_params == best_trial.params


def test_random_search_regression_runs():
    X, y = make_regression(n_samples=100, n_features=5, random_state=2)
    result = random_search("random_forest", "regression", X, y, n_trials=3, cv_folds=3, random_state=2)
    assert len(result.trials) == 3
    assert isinstance(result.best_score, float)
