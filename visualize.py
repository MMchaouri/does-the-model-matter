import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def load_results(results_dir: str = "results") -> list[dict]:
    results = []
    for p in sorted(Path(results_dir).glob("*.json")):
        results.append(json.loads(p.read_text()))
    return results


def _best_trial_fold_scores(result: dict) -> list[float]:
    best = max(result["trials"], key=lambda t: t["mean_score"])
    return best["fold_scores"]


def plot_cv_boxplot(results: list[dict], plots_dir: str) -> Path:
    rows = []
    for r in results:
        for score in _best_trial_fold_scores(r):
            rows.append({"model": r["model"], "dataset": r["dataset"], "score": score})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="dataset", y="score", hue="model", ax=ax)
    ax.set_title("Best-trial CV score by model and dataset")
    fig.tight_layout()

    out_path = Path(plots_dir) / "cv_score_boxplot.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_seed_variance(results: list[dict], plots_dir: str) -> Path:
    rows = []
    for r in results:
        label = f"{r['model']}\n{r['dataset']}"
        for s in r["seed_scores"]:
            rows.append({"combo": label, "mean_score": s["mean_score"]})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df, x="combo", y="mean_score", ax=ax)
    ax.set_title("Seed-to-seed score variance per (model, dataset)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()

    out_path = Path(plots_dir) / "seed_variance_boxplot.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_hp_influence(results: list[dict], plots_dir: str) -> list[Path]:
    by_model: dict[str, list[dict]] = {}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)

    out_paths: list[Path] = []
    for model_name, model_results in by_model.items():
        rows = []
        for r in model_results:
            for t in r["trials"]:
                row = {"dataset": r["dataset"], "mean_score": t["mean_score"], **t["params"]}
                rows.append(row)
        df = pd.DataFrame(rows)
        param_cols = [c for c in df.columns if c not in ("dataset", "mean_score")]
        numeric_param_cols = [c for c in param_cols if pd.api.types.is_numeric_dtype(df[c])]

        if not numeric_param_cols:
            continue

        fig, axes = plt.subplots(1, len(numeric_param_cols), figsize=(5 * len(numeric_param_cols), 4))
        if len(numeric_param_cols) == 1:
            axes = [axes]
        for ax, param in zip(axes, numeric_param_cols):
            sns.scatterplot(data=df, x=param, y="mean_score", hue="dataset", ax=ax, legend=False)
            ax.set_title(param)
        fig.suptitle(f"Hyperparameter influence: {model_name}")
        fig.tight_layout()

        out_path = Path(plots_dir) / f"hp_influence_{model_name}.png"
        fig.savefig(out_path)
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths


def plot_score_heatmap(results: list[dict], plots_dir: str) -> Path:
    rows = [{"model": r["model"], "dataset": r["dataset"], "best_score": r["best_score"]} for r in results]
    df = pd.DataFrame(rows)
    pivot = df.pivot(index="model", columns="dataset", values="best_score")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis", ax=ax)
    ax.set_title("Best CV score: model x dataset")
    fig.tight_layout()

    out_path = Path(plots_dir) / "score_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all(results_dir: str = "results", plots_dir: str = "plots") -> list[Path]:
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)
    if not results:
        raise SystemExit(f"No result JSON files found in {results_dir}. Run run_all.py first.")

    paths = [
        plot_cv_boxplot(results, plots_dir),
        plot_seed_variance(results, plots_dir),
        plot_score_heatmap(results, plots_dir),
    ]
    paths.extend(plot_hp_influence(results, plots_dir))
    return paths


if __name__ == "__main__":
    written = generate_all()
    for p in written:
        print(f"wrote {p}")
