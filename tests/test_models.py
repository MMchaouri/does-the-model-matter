import numpy as np
import pytest
from models import MODEL_SPECS, build_estimator

MODEL_NAMES = ["xgboost", "lightgbm", "random_forest"]


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_sample_params_returns_dict(model_name):
    rng = np.random.RandomState(0)
    params = MODEL_SPECS[model_name].sample_params(rng)
    assert isinstance(params, dict)
    assert len(params) > 0


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_sample_params_is_reproducible(model_name):
    params_a = MODEL_SPECS[model_name].sample_params(np.random.RandomState(42))
    params_b = MODEL_SPECS[model_name].sample_params(np.random.RandomState(42))
    assert params_a == params_b


def test_xgb_sample_params_within_ranges():
    rng = np.random.RandomState(1)
    for _ in range(50):
        p = MODEL_SPECS["xgboost"].sample_params(rng)
        assert 3 <= p["max_depth"] <= 10
        assert 0.01 <= p["learning_rate"] <= 0.3
        assert 50 <= p["n_estimators"] <= 500
        assert 0.5 <= p["subsample"] <= 1.0
        assert 0.5 <= p["colsample_bytree"] <= 1.0


def test_lgbm_sample_params_within_ranges():
    rng = np.random.RandomState(2)
    for _ in range(50):
        p = MODEL_SPECS["lightgbm"].sample_params(rng)
        assert 15 <= p["num_leaves"] <= 255
        assert 0.01 <= p["learning_rate"] <= 0.3
        assert 50 <= p["n_estimators"] <= 500
        assert 5 <= p["min_child_samples"] <= 100


def test_rf_sample_params_within_ranges():
    rng = np.random.RandomState(3)
    seen_none = False
    for _ in range(200):
        p = MODEL_SPECS["random_forest"].sample_params(rng)
        assert 50 <= p["n_estimators"] <= 500
        assert p["max_depth"] is None or 3 <= p["max_depth"] <= 30
        if p["max_depth"] is None:
            seen_none = True
        assert 1 <= p["min_samples_leaf"] <= 20
        assert p["max_features"] in ("sqrt", "log2", 0.3, 0.5, 0.7, 1.0)
    assert seen_none


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_build_estimator_has_sklearn_api(model_name, task_type):
    rng = np.random.RandomState(0)
    params = MODEL_SPECS[model_name].sample_params(rng)
    estimator = build_estimator(model_name, task_type, params, random_state=7)
    assert hasattr(estimator, "fit")
    assert hasattr(estimator, "predict")
    assert estimator.get_params()["random_state"] == 7
