from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split

from datasets import Dataset
from models import build_estimator


def best_result_for_dataset(results: list[dict], dataset_name: str) -> dict:
    candidates = [r for r in results if r["dataset"] == dataset_name]
    return max(candidates, key=lambda r: r["best_score"])


def _dataset_names(results: list[dict], dataset_loaders: dict) -> list[str]:
    return [name for name in dataset_loaders if any(r["dataset"] == name for r in results)]


def plot_feature_importance(
    results: list[dict], dataset_loaders: dict[str, Callable[[], Dataset]], plots_dir: str
) -> list[Path]:
    out_paths: list[Path] = []
    for dataset_name in _dataset_names(results, dataset_loaders):
        best = best_result_for_dataset(results, dataset_name)
        ds = dataset_loaders[dataset_name]()
        estimator = build_estimator(best["model"], best["task_type"], best["best_params"], random_state=0)
        estimator.fit(ds.X, ds.y)

        importances = getattr(estimator, "feature_importances_", None)
        if importances is None:
            continue

        order = importances.argsort()[::-1][:15]
        top_features = [ds.feature_names[i] for i in order]
        top_importances = importances[order]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top_features[::-1], top_importances[::-1])
        ax.set_title(f"Feature importance: {best['model']} on {dataset_name}")
        fig.tight_layout()

        out_path = Path(plots_dir) / f"feature_importance_{dataset_name}.png"
        fig.savefig(out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_roc_pr(
    results: list[dict], dataset_loaders: dict[str, Callable[[], Dataset]], plots_dir: str
) -> list[Path]:
    out_paths: list[Path] = []
    for dataset_name in _dataset_names(results, dataset_loaders):
        best = best_result_for_dataset(results, dataset_name)
        if best["task_type"] != "classification":
            continue
        ds = dataset_loaders[dataset_name]()
        X_train, X_test, y_train, y_test = train_test_split(
            ds.X, ds.y, test_size=0.2, random_state=0, stratify=ds.y
        )
        estimator = build_estimator(best["model"], best["task_type"], best["best_params"], random_state=0)
        estimator.fit(X_train, y_train)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        RocCurveDisplay.from_estimator(estimator, X_test, y_test, ax=axes[0])
        axes[0].set_title(f"ROC: {best['model']} on {dataset_name}")
        PrecisionRecallDisplay.from_estimator(estimator, X_test, y_test, ax=axes[1])
        axes[1].set_title(f"PR: {best['model']} on {dataset_name}")
        fig.tight_layout()

        out_path = Path(plots_dir) / f"roc_pr_{dataset_name}.png"
        fig.savefig(out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def plot_predicted_vs_actual(
    results: list[dict], dataset_loaders: dict[str, Callable[[], Dataset]], plots_dir: str
) -> list[Path]:
    out_paths: list[Path] = []
    for dataset_name in _dataset_names(results, dataset_loaders):
        best = best_result_for_dataset(results, dataset_name)
        if best["task_type"] != "regression":
            continue
        ds = dataset_loaders[dataset_name]()
        X_train, X_test, y_train, y_test = train_test_split(ds.X, ds.y, test_size=0.2, random_state=0)
        estimator = build_estimator(best["model"], best["task_type"], best["best_params"], random_state=0)
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_test, y_pred, alpha=0.6)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title(f"Predicted vs actual: {best['model']} on {dataset_name}")
        fig.tight_layout()

        out_path = Path(plots_dir) / f"pred_vs_actual_{dataset_name}.png"
        fig.savefig(out_path)
        plt.close(fig)
        out_paths.append(out_path)
    return out_paths


def generate_refit_plots(results_dir: str = "results", plots_dir: str = "plots") -> list[Path]:
    from run_all import DATASET_LOADERS
    from visualize import load_results

    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)
    if not results:
        raise SystemExit(f"No result JSON files found in {results_dir}. Run run_all.py first.")

    paths: list[Path] = []
    paths.extend(plot_feature_importance(results, DATASET_LOADERS, plots_dir))
    paths.extend(plot_roc_pr(results, DATASET_LOADERS, plots_dir))
    paths.extend(plot_predicted_vs_actual(results, DATASET_LOADERS, plots_dir))
    return paths


if __name__ == "__main__":
    written = generate_refit_plots()
    for p in written:
        print(f"wrote {p}")
