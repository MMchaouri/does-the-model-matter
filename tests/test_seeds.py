from sklearn.datasets import make_classification

from seeds import seed_variance


def test_seed_variance_returns_one_result_per_seed():
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    params = {"n_estimators": 50, "max_depth": 5, "min_samples_leaf": 1, "max_features": "sqrt"}
    seeds = [0, 1, 2]
    results = seed_variance("random_forest", "classification", X, y, params, seeds=seeds, cv_folds=3)
    assert len(results) == 3
    assert [r.seed for r in results] == seeds
    for r in results:
        assert 0.0 <= r.mean_score <= 1.0
        assert len(r.fold_scores) == 3


def test_seed_variance_different_seeds_can_differ():
    X, y = make_classification(n_samples=200, n_features=10, random_state=0)
    params = {"n_estimators": 20, "max_depth": 3, "min_samples_leaf": 1, "max_features": "sqrt"}
    results = seed_variance("random_forest", "classification", X, y, params, seeds=list(range(10)), cv_folds=3)
    scores = [r.mean_score for r in results]
    assert len(set(scores)) > 1
