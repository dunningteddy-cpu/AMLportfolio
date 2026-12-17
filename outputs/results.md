| Model | PR-AUC | ROC-AUC | Precision | Recall | Alerts | Alerts per fraud caught |
|---|---|---|---|---|---|---|
| Legacy rule (isFlaggedFraud) | 0.013 | 0.502 | 1.000 | 0.003 | 13 | 1.000 |
| Logistic regression (raw) | 0.716 | 0.976 | 0.132 | 0.894 | 27,225 | 7.596 |
| XGBoost (raw fields) | 0.965 | 0.999 | 0.788 | 0.952 | 4,849 | 1.270 |
| XGBoost (raw + engineered) | 1.000 | 1.000 | 1.000 | 0.970 | 3,889 | 1.000 |
