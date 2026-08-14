# ML for AML & Fraud Detection

An end-to-end machine learning pipeline for detecting money-laundering and 
fraudulent transactions in the PaySim synthetic banking dataset (6.36M 
transactions, ~0.13% fraud rate).

## What this project does
- Replaces a static, threshold-based AML rule with an imbalance-aware 
  XGBoost classifier
- Engineers domain-specific features from ledger accounting logic 
  (balance discrepancies, account-draining flags, transaction velocity)
- Evaluates using PR-AUC and recall rather than accuracy, given extreme 
  class imbalance
- Achieves >99% recall vs. a 0.20% baseline within this synthetic environment

## Important caveat
PaySim generates fraud in a near-deterministic way (fraudulent transfers 
reliably drain the origin account to $0), which makes certain features 
unusually strong signals. This project demonstrates feature engineering 
and imbalance-handling technique within a controlled synthetic dataset — 
it is **not** a validated real-world AML solution, and the "legacy rule" 
baseline used for comparison is a simplistic placeholder rather than a 
realistic production rules engine. See [Limitations](#limitations) below.

## Tech stack
Python, XGBoost, pandas, scikit-learn

## Limitations
[link to or reproduce your methodology slide here]
