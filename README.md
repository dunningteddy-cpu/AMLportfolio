# Fraud and AML Detection on 6.3M Banking Transactions (PaySim)

An end-to-end machine learning pipeline that replaces a static fraud rule with an imbalance-aware XGBoost model, evaluated the way a bank would actually use it: chronological splits, a pre-set recall target, and analyst workload measured in alerts per fraud caught.

> **Read this first.** PaySim is a simulator. Its fraud follows a near-deterministic pattern (fraudulent transfers drain the sender's account to zero), so strong scores here do not show that the model would work on real bank data. This project demonstrates method and engineering judgement, not a production AML system. See [Limitations](#limitations).

## Results

Held-out final time period: **408,077 transactions, 4,010 of them fraud (about 1%)**. The alert threshold for each model was set on a separate validation period to reach 95% recall, then applied unchanged.

| Model | PR-AUC | Precision | Recall | Alerts raised | Alerts per fraud caught | Fraud value caught |
|---|---|---|---|---|---|---|
| Legacy rule (`isFlaggedFraud`) | 0.013 | 100% | 0.3% | 13 | 1.0 | 1.1% |
| Logistic regression (raw fields) | 0.716 | 13.2% | 89.4% | 27,225 | 7.6 | 97.0% |
| XGBoost (raw fields) | 0.965 | 78.8% | 95.2% | 4,849 | 1.27 | 99.8% |
| XGBoost (raw + engineered) | 1.000 | 100% | 97.0% | 3,889 | 1.0 | 83.9% |

![Precision-recall curves](outputs/02_precision_recall.png)

### What the results show

- **The legacy rule is almost useless.** Across the full dataset it flags 16 of 8,213 frauds (0.19%) and catches about $78M of $12.06B stolen.
- **Model choice matters.** Logistic regression needs 7.6 alerts per real fraud. Gradient boosting on raw fields needs 1.27.
- **Feature engineering removes the false alarms.** Adding ledger-based features lifts precision from 78.8% to 100% and cuts alerts by about 20%, at the same recall target.
- **Recall by count is not recall by value.** The engineered model catches 97.0% of fraud cases but only 83.9% of fraud *value*, so it misses some of the largest cases. The raw-field model catches 99.8% of value. A real team would weigh this trade-off, and a cost-weighted threshold is the obvious next step.
- **The perfect precision is a warning, not a trophy.** `errorBalanceOrig` alone carries about 61% of the model's importance (chart below). That is the simulator's fraud signature, not a real-world pattern. See Limitations.

![Feature importance](outputs/04_feature_importance.png)

## What makes this more than a notebook

1. **Chronological split.** Train on the earliest 70% of time steps, validate on the next 15%, test on the final 15%. A random split lets the model see the future; this doesn't.
2. **Honest baselines.** Results are compared against the legacy rule, a logistic regression, and XGBoost on raw fields alone, so the lift from feature engineering is measured rather than assumed.
3. **Operational metrics.** Besides PR-AUC, the report gives alerts raised, alerts per true fraud caught, false-positive rate, and the share of fraud *value* caught. These are the numbers an investigations team cares about.
4. **Threshold chosen without peeking.** The decision threshold is set on validation data to hit a target recall, never tuned on the test set.
5. **Reproducible.** One command, a fixed random seed, pinned dependencies, no hard-coded file paths.

## Method

**Scope.** Only `TRANSFER` and `CASH_OUT` transactions contain fraud in PaySim, so the model is trained on those (about 2.8M rows in total, before the time split).

**Features** (ledger logic and AML typologies):

| Feature | Idea |
|---|---|
| `errorBalanceOrig` | Sender's balance change does not match the amount sent |
| `errorBalanceDest` | Recipient's balance change does not match the amount received |
| `isAccountWiped` | Sender's account drained to exactly zero (a classic mule or cash-out pattern) |
| `amountToBalanceRatio` | Share of the sender's balance moved in one transaction |
| `destWasEmpty` | Funds sent to an empty account |
| `logAmount`, `hourOfDay` | Scale and time-of-day context |

**Model.** XGBoost with `scale_pos_weight` for the ~0.3% class imbalance, histogram trees, and early stopping on validation PR-AUC.

## Run it

```bash
git clone https://github.com/dunningteddy-cpu/AMLportfolio.git
cd AMLportfolio
pip install -r requirements.txt

# Download PaySim from Kaggle ("Synthetic Financial Datasets For Fraud Detection")
# and place the file at data/archive.zip (or any .csv / .zip path)
python src/aml_pipeline.py --data data/archive.zip
```

Options: `--out outputs` (output folder) and `--target-recall 0.95`.

## Limitations

- **Synthetic data.** PaySim fraud reliably empties the origin account, so features such as `isAccountWiped` and `errorBalanceOrig` are far stronger than in real life. They are tightly coupled to how the simulator creates fraud labels.
- **Weak baseline.** `isFlaggedFraud` is a near-inert column in the dataset, not a realistic bank rules engine. The comparison shows the weakness of static thresholds in principle, not a fair benchmark against production systems.
- **No customer history.** Account identifiers rarely repeat in PaySim, so rolling velocity or network features cannot be built meaningfully here.
- **Not validated for deployment.** A real system would need real transaction data, diverse fraud typologies, a realistic rules baseline, explainability for investigators, and drift monitoring.

## Possible extensions

- Repeat the evaluation on a real-world-style dataset with less leaky features
- Add SHAP explanations for individual alerts
- Cost-sensitive threshold selection using investigation cost against fraud loss
- Graph features linking senders and recipients

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib, seaborn.

## About

Built by Teddy Dunning, Business Analytics graduate, University of Southampton.
