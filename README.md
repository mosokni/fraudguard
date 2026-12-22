# FraudGuard

Credit card fraud detection: four models compared on a heavily imbalanced dataset, a simulated live transaction stream, and a Streamlit dashboard with email alerts.

BSc Computer Science dissertation, Middlesex University London (2026).

## Results

Held-out test set of 56,746 transactions, 95 of them fraud. Precision and recall are at a 0.3 threshold.

| Model | CV PR-AUC (5-fold) | Test PR-AUC | Precision | Recall | False alarms | Missed frauds |
|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.753 | 0.672 | 0.027 | 0.874 | 3,021 | 12 |
| HistGradientBoosting, calibrated | 0.773 | 0.763 | 0.863 | 0.726 | 11 | 26 |
| Extra Trees | **0.846** | 0.816 | 0.913 | 0.768 | 7 | 22 |
| XGBoost | 0.844 | **0.834** | 0.923 | 0.758 | 6 | 23 |

Extra Trees and XGBoost are effectively tied in cross-validation. Both beat the baseline clearly: at the same threshold, XGBoost raises 6 false alarms where logistic regression raises 3,021.

![XGBoost precision-recall curve](models/eval/pr_curve_xgboost.png)

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, ULB): 284,807 card transactions over two days in September 2013, 492 of them fraud (0.17%). `V1` to `V28` are PCA components; `Time` and `Amount` are the original values.

The file is too large for GitHub. Download `creditcard.csv` and put it in `data/`.

## Method

- **Duplicates removed first.** The dataset has 1,081 exact duplicate rows. Left in, copies of one transaction can land in both train and test and inflate the scores.
- **Split.** 80/20, stratified so both sides keep the same fraud rate, with a fixed seed.
- **Metric.** PR-AUC. With 0.17% fraud, ROC-AUC looks good even for weak models: the baseline scores 0.966.
- **Imbalance.** Logistic regression and HistGradientBoosting use `class_weight="balanced"`. Extra Trees and XGBoost are unweighted, to avoid distorting their probabilities. No resampling.
- **Calibration.** HistGradientBoosting is wrapped in 3-fold isotonic calibration.
- **Threshold.** 0.3 by default, on the assumption that a missed fraud costs more than a false alarm. It was not optimised against a cost model. The dashboard slider changes it live.

## How it works

`evaluate.py` trains and compares the models. `stream.py` replays the dataset as a simulated feed and writes scores to a CSV. `streamlit_app.py` reads that CSV and shows risk labels, live metrics and alerts.

| Risk | Fraud probability |
|---|---|
| HIGH | 0.80 or above |
| MEDIUM | from the threshold up to 0.80 |
| LOW | below the threshold |

## Run it

```bash
git clone https://github.com/mosokni/fraudguard.git
cd fraudguard
python -m venv .venv && source .venv/bin/activate
pip install -r Requirements.TXT

# Train and evaluate all four models
python src/fraudguard/evaluate.py --data data/creditcard.csv --outdir models/eval

# Score the full dataset at once
python src/fraudguard/stream.py --data data/creditcard.csv \
  --model models/eval/xgboost.joblib --test-ids models/eval/test_ids.csv \
  --threshold 0.3 --limit 284807 --sample head --batch

# Open the dashboard
streamlit run streamlit_app.py
```

For a live feed, replace `--batch` with `--speed 5` (transactions per second). With `--test-ids`, the dashboard measures performance only on transactions the models never trained on.

Email alerts are optional. Set `FRAUDGUARD_SENDER`, `FRAUDGUARD_PASSWORD` (a Gmail app password) and `FRAUDGUARD_RECEIVER` as environment variables.

## Limitations

- The stream replays historical data. It is not connected to a payment system.
- The split is random, not time-based, so it does not test how the models handle future fraud patterns.
- With 95 frauds in the test set, small differences between models are not conclusive.
- The features are anonymised, so predictions cannot be explained in business terms.

## Author

Mohamed Esokni, [LinkedIn](https://www.linkedin.com/in/mohamed-esokni-5240411a1)
