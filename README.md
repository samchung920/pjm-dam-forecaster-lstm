# DAM forecaster LSTM: PJM day-ahead electricity prices

A leakage-safe hourly LSTM that forecasts PJM day-ahead (DAM) electricity prices. It uses only
information available before the market's bid deadline, and it is benchmarked against naive
persistence and a random forest.

**Context.** This is the final project for CS 1090B, Advanced Topics in Data Science (Harvard,
Spring 2026), by Group 25: Sam Chung, Anthony Shen, Lewis Tu and Allie Zong.

![Test RMSE by model](lstm_outputs/model_comparison.png)

## The question

Can a sequence model forecast tomorrow's hourly PJM prices better than strong naive baselines,
while respecting the day-ahead market cutoff?

Bids for delivery day D close at 10:30 ET on day D−1. A forecast that uses anything observed
after that point, even the previous hour's price, is not usable in practice. This project
enforces that rule throughout.

## Key results

The test set is the last 15% of delivery days, held out by time. Errors are in $/MWh.

| Model | Test MAE | Test RMSE |
|---|---|---|
| **Hourly LSTM** | **7.69** | 13.86 |
| Random forest | 8.04 | **13.26** |
| Persistence, 48 h (price two days earlier) | 14.72 | 23.71 |
| Persistence, 168 h (price one week earlier) | 23.88 | 49.25 |

- **The LSTM cut test RMSE by 41.5%** relative to the strongest naive baseline (48-hour
  persistence), and roughly halved MAE.
- **The random forest stayed competitive.** In the reported run, the LSTM was better on typical
  hours (lower MAE) and the random forest limited large misses during spikes slightly better
  (lower RMSE). The margin between them is within run-to-run variation (see Reproduce).
- **Features mattered as much as architecture.** By permutation importance, the day-ahead load
  forecast is the most important single feature, followed by the generation outage forecast.
  At the group level, the forecast features rank first.
- **Validation and test errors differ by regime, not by bug.** The validation block fell in a
  volatile winter (RMSE 177.9) and the test block did not. That is why validation is used only
  for model selection.

## Approach

- **Data.** PJM public data for the RTO zone, hourly from April 2025 to April 2026:
  - day-ahead LMPs;
  - the day-ahead load forecast;
  - the forecast generation outages;
  - generation by fuel type.
- **Leakage-safe features.**
  - Unsafe columns are dropped: the 1-hour and 24-hour price lags and the rolling mean.
  - Price lags are kept at 48 and 168 hours, and every realized generation series is lagged by
    48 hours.
  - A rolling price feature is computed only from prices before the cutoff.
  - Assertion checks confirm the cutoff on randomly sampled delivery days (notebook §2.4).
- **Model.** A PyTorch LSTM predicts one delivery-hour price from a 48-hour window of 25
  features. Features and targets are scaled on the training set only.
- **Selection.** A random search over lookback, hidden size, layers, dropout, learning rate and
  batch size, scored on validation RMSE. The final model has a 48-hour lookback, 128 hidden
  units, 1 layer, dropout 0.3, learning rate 1e-3 and batch size 32.
- **Evaluation.** The train / validation / test split is 70 / 15 / 15, chronological by delivery
  day. Every baseline is scored on exactly the same test hours as the LSTM.

## Reproduce

Python 3.12. The raw PJM files are committed under `data/`, and the merged table is
`initial_data.csv`, so no download is needed.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute cs1090b_ms4_main_group25.ipynb --output executed.ipynb
```

The notebook writes its metrics, model and figures to `lstm_outputs/`. To explore it
interactively instead, `pip install jupyterlab` and open the notebook.

**Reproducibility.** The notebook seeds every random number generator, but the LSTM's results
still depend on the PyTorch version and the device:

| Setup | Run time | LSTM test MAE / RMSE | Random forest test MAE / RMSE |
|---|---|---|---|
| Reported results | | 7.69 / 13.86 | 8.04 / 13.26 |
| Pinned requirements, Apple M2 GPU (PyTorch 2.11) | 5 min | 7.69 / 13.86 | 8.02 / 13.23 |
| CPU only, PyTorch 2.16 | 18 min | 8.47 / 14.21 | 8.02 / 13.23 |

- **GPU vs CPU:** small floating-point differences change when early stopping triggers, so the
  hyperparameter search can pick a different model. On the CPU run it picked 2 layers and
  learning rate 5e-4.
- **Random forest:** it differs slightly with the scikit-learn version.
- **Persistence baselines:** they are identical everywhere.
- **Robust conclusion:** both learned models cut test RMSE by about 40% against 48-hour
  persistence. Which of the two wins on MAE depends on the run.

The notebook picks a CUDA GPU, then an Apple GPU, then the CPU. On older macOS versions, newer
PyTorch releases can fail on the Apple GPU with a Metal "language version" error. The pinned
PyTorch 2.11 avoids it.

## Repository layout

```
cs1090b_ms4_main_group25.ipynb   final pipeline: EDA recap, persistence, LSTM, baselines, importance, discussion
data_preprocess.ipynb            milestone 2: data sourcing, preprocessing and EDA
02_baseline_modeling.ipynb       milestone 3: baseline models
data/                            raw PJM data (DA LMPs, load forecast, outages, generation by fuel)
initial_data.csv                 merged hourly feature table
lstm_outputs/                    trained model, metrics, test predictions, importance, figures
plots/                           EDA figures
```

## Next steps

- Use rolling-origin cross-validation instead of a single validation block.
- Add weather, fuel prices and finer-grained outage data.
- Try spike-aware or probabilistic models, such as quantile regression, Huber loss, or a spike
  classifier followed by a price regressor.
