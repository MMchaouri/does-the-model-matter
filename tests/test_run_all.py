import json

from sklearn.datasets import make_classification

import run_all
from datasets import Dataset


def _synthetic_dataset() -> Dataset:
    import pandas as pd

    X, y = make_classification(n_samples=60, n_features=4, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
    y = pd.Series(y)
    return Dataset(X=X, y=y, task_type="classification", feature_names=list(X.columns), name="synthetic")


def test_run_combo_writes_expected_json(tmp_path):
    ds = _synthetic_dataset()
    path = run_all.run_combo(
        model_name="random_forest",
        dataset_name="synthetic",
        ds=ds,
        n_trials=3,
        seeds=[0, 1],
        cv_folds=3,
        results_dir=str(tmp_path),
    )
    assert path.exists()
    payload = json.loads(path.read_text())
    assert payload["model"] == "random_forest"
    assert payload["dataset"] == "synthetic"
    assert payload["task_type"] == "classification"
    assert payload["metric"] == "roc_auc"
    assert len(payload["trials"]) == 3
    assert len(payload["seed_scores"]) == 2
    assert "best_params" in payload
    assert "best_score" in payload


def test_main_smoke_runs_one_combo(tmp_path, monkeypatch):
    ds = _synthetic_dataset()
    monkeypatch.setitem(run_all.DATASET_LOADERS, "spaceship_titanic", lambda: ds)
    written = run_all.main(smoke=True, results_dir=str(tmp_path))
    assert len(written) == 1
    payload = json.loads(written[0].read_text())
    assert len(payload["trials"]) == 3
    assert len(payload["seed_scores"]) == 2
