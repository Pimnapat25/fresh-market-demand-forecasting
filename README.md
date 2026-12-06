# Fresh-Market Demand Forecasting

Axons Demand Forecasting Hackathon (Super AI Engineer Season 5), organized by Axons – CPF (Thailand), May 2025. Team result: 1st Runner-up and Best Performance Team.
Team project. My part: the main forecasting pipeline (data prep, event features, AutoGluon training) for Problem 1 and a Chronos run for Problem 2. This repo is a clean rewrite of my notebooks.

## Highlights

- **246,344** customer-product series forecast **21** days ahead.
- polars pipeline: pair filtering, zero-filled daily grid, and event features smoothed with a 31-day kernel.
- Seven models compared on the same time holdout: Chronos-Bolt (fine-tuned, with a CatBoost covariate regressor), TFT, PatchTST, DeepAR, WaveNet and a LightGBM-based tabular model.
- Weighted Chronos + WaveNet ensemble: validation MAE **12.49** vs **18.98** for the tabular model, **34%** lower.
- Post-processing that zeroes forecasts below an item's historical minimum order.

## Question

Forecast daily order weight for every (customer, product) pair over the next 21 days. Which model family gives the lowest MAE on a held-out window: a pretrained time-series foundation model (Chronos-Bolt) with a covariate regressor, deep models trained from scratch (TFT, DeepAR, PatchTST, WaveNet), or a tabular gradient-boosting model?

## Data and split

The organizer provided order history per (customer, product) pair, a test file listing the pairs and 21 dates to forecast, and an event calendar. It is not redistributable and is not included; `data/README.md` describes the layout and schema. The task has two sub-problems on two product groups, called Problem 1 and Problem 2 here.

- **Problem 1**: one series per pair that appears in both the history and the test file. **279,529** series after filtering. AutoGluon drops series shorter than 43 days from training, leaving **246,344** series.
- **Problem 2**: one series per pair for products in the test file, **32,768** series, all on the same daily grid.
- **Split**: the last 21 days of each series are the validation window (one window, AutoGluon's default). In the Problem 2 run the final 21 days were held out first, so validation was on the 21 days before them.

## Baseline

DirectTabular from the same Problem 1 run: AutoGluon's tabular model (LightGBM on lag and calendar features), validated on the same window. A rule-based baseline (order on the same date last year, as-of lookup) is in `src/demand_fc/baseline.py`. No MAE was logged for it.

## Method

Data prep (`src/demand_fc/data.py`, `features.py`, polars):

1. **Pair filter**. Keep only history for pairs that must be forecast (Problem 1: the exact pair; Problem 2: any customer for a test product). This cut the work before any heavy step.
2. **Daily grid**. Combine same-day orders (mean in Problem 1, median in Problem 2), then add a zero row for every day with no order. Problem 1 series start at their first order; Problem 2 series all start at the first date. The original notebook looped over every pair in pandas; here the grid is one `date_ranges` + `explode` expression.
3. **Static features** (Problem 1). One row of categorical attributes per pair (warehouse, price class, product groups, unit).
4. **Event features**. Four 0/1 flags per day (general, Chinese, public holiday, Buddhist events), convolved with a 31-day signed ramp kernel: the signal rises over the 15 days before an event and is negative over the 15 days after. These are known covariates, so they are also built for the forecast days. Problem 2 uses a plain holiday flag plus sin/cos encodings of day of month and weekday.

Training (`src/demand_fc/model.py`): one AutoGluon `TimeSeriesPredictor` per problem, `prediction_length=21`, MAE, daily frequency. The model list comes from the config:

- **Problem 1**: Chronos-Bolt-Base fine-tuned, with a CatBoost covariate regressor and standard target scaling; TFT; PatchTST; DeepAR; WaveNet; DirectTabular; then AutoGluon's greedy weighted ensemble.
- **Problem 2**: Chronos-Bolt-Base without fine-tuning, with a CatBoost covariate regressor. The original run also passed two product attribute columns as covariates; the default config here leaves them out.

All models are global (one model for all series), which is what made 246k series fit in one run. The full Problem 1 run took **9,244 s** on a 64-core CPU node with no GPU.

Post-processing (`src/demand_fc/postprocess.py`, Problem 1): forecasts under 1 become 0, and forecasts at or below 0.75 x the pair's smallest past order become 0 (a forecast that low is more likely a no-order day). No logged score isolates the effect of these rules.

## Results

MAE in order-weight units, lower is better. These are validation scores from the training logs, not leaderboard scores. AutoGluon prints MAE with a flipped sign; it is reported here as a positive number.

| metric | test set | baseline | mine |
|---|---|---|---|
| MAE | Problem 1, last 21 days per series (246,344 series) | **18.9786** (DirectTabular) | **12.4878** (weighted ensemble) |
| MAE | Problem 2, 21-day validation window (32,768 series) | not logged | **0.8554** (Chronos-Bolt-Base + CatBoost regressor) |

Problem 1, every model on the same validation window:

| model | val MAE | train time (s) |
|---|---|---|
| Weighted ensemble (Chronos 0.71, WaveNet 0.29) | **12.4878** | 204 |
| Chronos-Bolt-Base, fine-tuned, CatBoost regressor | **12.5320** | 1,440 |
| WaveNet | **12.7081** | 363 |
| TFT | **13.0945** | 555 |
| DeepAR | **13.9878** | 348 |
| PatchTST | **14.2379** | 138 |
| DirectTabular | **18.9786** | 81 |

The two problems have different target scales, so their MAEs are not comparable. The original run used AutoGluon 1.3.1; this repo pins 1.5.0, so a rerun may give slightly different numbers.

## What didn't work

- **Tabular boosting on lags**. DirectTabular was the worst model by a wide margin (18.98 vs 12.53 for Chronos). On these sparse, intermittent series the sequence models and the pretrained model did better.
- **Prediction cost**. Validation prediction was the slowest part, not training: DeepAR took 2,291 s and WaveNet 1,859 s to predict the validation window, and fine-tuning Chronos on CPU took 1,440 s. A GPU was not available for this run.
- **Short series**. 33,185 Problem 1 series had fewer than 43 days of history. AutoGluon left them out of training and validation. The global models still forecast them, but their quality is not measured by the score above.
- **Kernel confusion**. The feature notebook defines two kernels (a symmetric triangle and the signed ramp). One copy of the notebook ran both in sequence, smoothing an already smoothed signal. The run behind the scores above used the signed ramp on the raw flags. This repo applies exactly one kernel, chosen in the config. No kernel ablation was logged.
- **Random splits**. A separate notebook trained XGBoost and CatBoost regressors on a random 80/20 row split. A random split puts future days in training, so those scores are not comparable and are not reported. That code is not included.

## Next steps

- Score the rule-based baseline on the same validation window.
- Use several validation windows (`num_val_windows`) instead of one.
- Ablate the event kernel (none / triangle / signed ramp) and the post-processing rules.
- Give short series a separate model or a fallback rule, and measure them.
- Fine-tune Chronos on a GPU and try the larger Chronos-Bolt sizes.

## How to reproduce

```bash
pip install -r requirements-dev.txt
pip install -e .

# no private data needed: synthetic 20 series x 120 days, 7-day horizon,
# Naive / SeasonalNaive / DirectTabular only, CPU, about a minute
python scripts/train.py --config configs/problem1.yaml --dry-run
python scripts/evaluate.py --config configs/problem1.yaml --dry-run
pytest -q

# real data (see data/README.md)
python scripts/train.py --config configs/problem1.yaml
python scripts/evaluate.py --config configs/problem1.yaml
python scripts/train.py --config configs/problem1.yaml --full   # refit on all days for the final forecast
```

`train.py` holds out the last 21 days and fits the configured models; AutoGluon validates on the 21 days before that and the leaderboard goes to `outputs/<problem>/leaderboard.json`. `evaluate.py` scores every model and the previous-year baseline on the held-out 21 days, before and after post-processing, and writes `metrics.json`. The dry run leaves out Chronos because AutoGluon downloads its weights from the Hugging Face Hub, and the tests run without network. Seeds are set from the config.

## Based on

- Chronos: Learning the Language of Time Series (Ansari et al., 2024) - https://arxiv.org/abs/2403.07815
- AutoGluon-TimeSeries: AutoML for Probabilistic Time Series Forecasting (Shchur et al., 2023) - https://arxiv.org/abs/2308.05566
- Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting (Lim et al., 2019) - https://arxiv.org/abs/1912.09363
- WaveNet: A Generative Model for Raw Audio (van den Oord et al., 2016) - https://arxiv.org/abs/1609.03499
- DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks (Salinas et al., 2017) - https://arxiv.org/abs/1704.04110
- A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (Nie et al., 2022) - https://arxiv.org/abs/2211.14730
- CatBoost: unbiased boosting with categorical features (Prokhorenkova et al., 2017) - https://arxiv.org/abs/1706.09516
