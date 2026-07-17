# man4: XGBoost vs LightGBM vs RandomForest

Compares XGBoost, LightGBM, and RandomForest across three datasets, each
chosen so one model has a natural edge:

| Dataset | Task | Favors |
|---|---|---|
| Spaceship Titanic | binary classification (AUC) | XGBoost |
| TalkingData AdTracking sample | binary classification (AUC), imbalanced | LightGBM |
| Red Wine Quality | regression (R^2) | RandomForest |

Couldnt download all three tho. one will do.

## Setup

1. Kaggle credentials — one of:
   - `~/.kaggle/access_token` containing your API token
   - `~/.kaggle/kaggle.json`
   - `KAGGLE_API_TOKEN` environment variable
2. `uv sync`
3. `uv run python download.py`

## Run

```bash
uv run python run_all.py --smoke     # sanity check, ~seconds
uv run python run_all.py             # full run, all 9 combos
uv run python visualize.py           # boxplots, hp influence, heatmap
uv run python visualize_refit.py     # feature importance, ROC/PR, predicted-vs-actual
```

## Tests

```bash
uv run pytest
```

Tests use synthetic/fixture data - no Kaggle credentials or network needed.
