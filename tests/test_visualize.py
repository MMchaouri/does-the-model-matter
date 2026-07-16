import json

import visualize

FIXTURE_RESULTS = [
    {
        "model": "random_forest",
        "dataset": "spaceship_titanic",
        "task_type": "classification",
        "metric": "roc_auc",
        "trials": [
            {"params": {"n_estimators": 50, "max_depth": 5}, "mean_score": 0.80, "fold_scores": [0.79, 0.81, 0.80]},
            {"params": {"n_estimators": 100, "max_depth": 10}, "mean_score": 0.85, "fold_scores": [0.84, 0.86, 0.85]},
        ],
        "best_params": {"n_estimators": 100, "max_depth": 10},
        "best_score": 0.85,
        "seed_scores": [
            {"seed": 0, "mean_score": 0.84, "fold_scores": [0.83, 0.85, 0.84]},
            {"seed": 1, "mean_score": 0.86, "fold_scores": [0.85, 0.87, 0.86]},
        ],
    },
    {
        "model": "xgboost",
        "dataset": "spaceship_titanic",
        "task_type": "classification",
        "metric": "roc_auc",
        "trials": [
            {"params": {"n_estimators": 60, "max_depth": 4}, "mean_score": 0.82, "fold_scores": [0.81, 0.83, 0.82]},
        ],
        "best_params": {"n_estimators": 60, "max_depth": 4},
        "best_score": 0.82,
        "seed_scores": [
            {"seed": 0, "mean_score": 0.81, "fold_scores": [0.80, 0.82, 0.81]},
        ],
    },
]


def _write_fixture_results(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    for r in FIXTURE_RESULTS:
        out = results_dir / f"{r['model']}_{r['dataset']}.json"
        out.write_text(json.dumps(r))
    return results_dir


def test_load_results_reads_all_json_files(tmp_path):
    results_dir = _write_fixture_results(tmp_path)
    results = visualize.load_results(str(results_dir))
    assert len(results) == 2
    models = {r["model"] for r in results}
    assert models == {"random_forest", "xgboost"}


def test_plot_cv_boxplot_creates_file(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    path = visualize.plot_cv_boxplot(FIXTURE_RESULTS, str(plots_dir))
    assert path.exists()
    assert path.stat().st_size > 0


def test_plot_seed_variance_creates_file(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    path = visualize.plot_seed_variance(FIXTURE_RESULTS, str(plots_dir))
    assert path.exists()
    assert path.stat().st_size > 0


def test_plot_hp_influence_creates_one_file_per_model(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    paths = visualize.plot_hp_influence(FIXTURE_RESULTS, str(plots_dir))
    assert len(paths) == 2
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_plot_score_heatmap_creates_file(tmp_path):
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    path = visualize.plot_score_heatmap(FIXTURE_RESULTS, str(plots_dir))
    assert path.exists()
    assert path.stat().st_size > 0
