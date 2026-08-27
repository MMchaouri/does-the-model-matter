# Tabular Model Showdown: XGBoost vs LightGBM vs RandomForest

Everyone has an opinion on which gradient boosting library "wins," so I wanted to actually check, on datasets picked so each model has a natural edge, and with enough seeds run to know whether a win is real or just noise.

Three datasets, each chosen to favor a different model going in:

| Dataset | Task | Expected to favor |
|---|---|---|
| Spaceship Titanic | binary classification (AUC) | XGBoost |
| TalkingData AdTracking sample | binary classification (AUC), imbalanced | LightGBM |
| Red Wine Quality | regression (R²) | RandomForest |

Couldn't get all three downloaded (Kaggle competition access issues on two of them), so only Red Wine Quality has a full run. Still enough to make the noise-vs-signal point, which was the actual thing I cared about.

## What I actually found

For each model I ran a 40-trial random hyperparameter search with 5-fold CV, then took the best config and reran it across 10 different random seeds to see how much the score moves around on its own.

Best R² per model on Red Wine Quality:

| Model | Best R² |
|---|---|
| RandomForest | 0.491 |
| XGBoost | 0.487 |
| LightGBM | 0.450 |

RandomForest technically "wins," matching the hypothesis. But once you look at the 10-seed spread, RandomForest ranges roughly 0.478-0.507 and XGBoost 0.476-0.523, so those two overlap completely. The 0.004 gap between them means nothing, it's smaller than the noise from just changing the random seed. LightGBM's gap is bigger than its own seed spread though, so that one's a real, if modest, difference.

The lesson I took from this: a single best-hyperparameter run isn't enough to call a winner between two close models. If I only had the top row of the table, I'd have written a confident sentence about RandomForest being better here. It isn't, not detectably.

## How it works

- `datasets.py`: loads and lightly preprocesses each dataset (median/mode imputation, one-hot encoding where needed)
- `models.py`: model specs and hyperparameter sampling ranges for each of the three algorithms
- `search.py`: random search with stratified/plain K-fold CV depending on task type
- `seeds.py`: reruns the best config found by the search across multiple seeds to measure variance
- `run_all.py`: runs every model/dataset combination and writes results as JSON
- `visualize.py` / `visualize_refit.py`: score boxplots, hyperparameter-influence plots, a results heatmap, feature importance, and (for classification) ROC/PR curves

## Setup

1. Kaggle credentials, one of:
   - `~/.kaggle/access_token` containing your API token
   - `~/.kaggle/kaggle.json`
   - `KAGGLE_API_TOKEN` environment variable
2. `uv sync`
3. `uv run python download.py`

## Run

```bash
uv run python run_all.py --smoke     # sanity check, a few seconds
uv run python run_all.py             # full run, all 9 combos
uv run python visualize.py           # boxplots, hp influence, heatmap
uv run python visualize_refit.py     # feature importance, ROC/PR, predicted-vs-actual
```

## Tests

```bash
uv run pytest
```

Tests use synthetic/fixture data, no Kaggle credentials or network needed.
