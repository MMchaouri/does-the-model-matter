import argparse
import json
from pathlib import Path
from typing import Callable

from datasets import Dataset, load_spaceship, load_talkingdata, load_winequality
from search import random_search
from seeds import seed_variance

MODEL_NAMES: list[str] = ["xgboost", "lightgbm", "random_forest"]

DATASET_LOADERS: dict[str, Callable[[], Dataset]] = {
    "spaceship_titanic": load_spaceship,
    "talkingdata": load_talkingdata,
    "winequality_red": load_winequality,
}

COMBOS: list[tuple[str, str]] = [
    (model, dataset) for model in MODEL_NAMES for dataset in DATASET_LOADERS
]


def run_combo(
    model_name: str,
    dataset_name: str,
    ds: Dataset,
    n_trials: int,
    seeds: list[int],
    cv_folds: int,
    results_dir: str,
) -> Path:
    search_result = random_search(
        model_name, ds.task_type, ds.X, ds.y, n_trials=n_trials, cv_folds=cv_folds, random_state=0
    )
    seed_results = seed_variance(
        model_name, ds.task_type, ds.X, ds.y, search_result.best_params, seeds=seeds, cv_folds=cv_folds
    )
    metric = "roc_auc" if ds.task_type == "classification" else "r2"

    payload = {
        "model": model_name,
        "dataset": dataset_name,
        "task_type": ds.task_type,
        "metric": metric,
        "trials": [
            {"params": t.params, "mean_score": t.mean_score, "fold_scores": t.fold_scores}
            for t in search_result.trials
        ],
        "best_params": search_result.best_params,
        "best_score": search_result.best_score,
        "seed_scores": [
            {"seed": s.seed, "mean_score": s.mean_score, "fold_scores": s.fold_scores} for s in seed_results
        ],
    }

    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{model_name}_{dataset_name}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


def main(smoke: bool = False, results_dir: str = "results") -> list[Path]:
    n_trials = 3 if smoke else 40
    seeds = list(range(2)) if smoke else list(range(10))
    cv_folds = 3 if smoke else 5
    combos = COMBOS[:1] if smoke else COMBOS

    dataset_cache: dict[str, Dataset] = {}
    written: list[Path] = []
    for model_name, dataset_name in combos:
        if dataset_name not in dataset_cache:
            dataset_cache[dataset_name] = DATASET_LOADERS[dataset_name]()
        ds = dataset_cache[dataset_name]
        path = run_combo(model_name, dataset_name, ds, n_trials, seeds, cv_folds, results_dir)
        written.append(path)
        print(f"wrote {path}")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    main(smoke=args.smoke, results_dir=args.results_dir)
