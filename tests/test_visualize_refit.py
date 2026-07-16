import pandas as pd
from sklearn.datasets import make_classification, make_regression

import visualize_refit
from datasets import Dataset

RESULTS = [
    {
        "model": "random_forest",
        "dataset": "clf_ds",
        "task_type": "classification",
        "best_params": {"n_estimators": 30, "max_depth": 4, "min_samples_leaf": 1, "max_features": "sqrt"},
        "best_score": 0.9,
    },
    {
        "model": "xgboost",
        "dataset": "clf_ds",
        "task_type": "classification",
        "best_params": {"n_estimators": 20, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8},
        "best_score": 0.8,
    },
    {
        "model": "random_forest",
        "dataset": "reg_ds",
        "task_type": "regression",
        "best_params": {"n_estimators": 30, "max_depth": 4, "min_samples_leaf": 1, "max_features": "sqrt"},
        "best_score": 0.7,
    },
]


def _clf_dataset() -> Dataset:
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    return Dataset(X=X, y=pd.Series(y), task_type="classification", feature_names=list(X.columns), name="clf_ds")


def _reg_dataset() -> Dataset:
    X, y = make_regression(n_samples=100, n_features=5, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    return Dataset(X=X, y=pd.Series(y), task_type="regression", feature_names=list(X.columns), name="reg_ds")


LOADERS = {"clf_ds": _clf_dataset, "reg_ds": _reg_dataset}


def test_best_result_for_dataset_picks_highest_score():
    best = visualize_refit.best_result_for_dataset(RESULTS, "clf_ds")
    assert best["model"] == "random_forest"
    assert best["best_score"] == 0.9


def test_plot_feature_importance_creates_one_file_per_dataset(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    paths = visualize_refit.plot_feature_importance(RESULTS, LOADERS, str(plots_dir))
    assert len(paths) == 2
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_plot_roc_pr_creates_one_file_for_classification_dataset(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    paths = visualize_refit.plot_roc_pr(RESULTS, LOADERS, str(plots_dir))
    assert len(paths) == 1
    assert paths[0].exists()
    assert paths[0].stat().st_size > 0


def test_plot_predicted_vs_actual_creates_one_file_for_regression_dataset(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    paths = visualize_refit.plot_predicted_vs_actual(RESULTS, LOADERS, str(plots_dir))
    assert len(paths) == 1
    assert paths[0].exists()
    assert paths[0].stat().st_size > 0
