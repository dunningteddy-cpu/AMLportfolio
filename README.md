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
## Limitations

**PaySim's fraud signature is near-deterministic.** Fraudulent transfers in 
this dataset reliably drain the origin account to exactly $0. As a result, 
features like `isAccountWiped` and `errorBalanceOrig` are unusually strong 
predictors — not because they generalize to real-world fraud, where account 
draining is far less consistent, but because of how the simulator generates 
its fraud labels.

**Framing of this project's contribution.** This work demonstrates feature 
engineering that correctly identifies and exploits PaySim's ledger-based 
fraud signature, and shows the value of domain-specific feature design 
within a controlled synthetic environment. It should not be read as a 
general breakthrough in AML detection applicable across all transaction 
types and fraud typologies.

**Baseline comparison caveat.** The "legacy rule" baseline (`isFlaggedFraud`) 
is a near-inert, hardcoded column in the PaySim dataset itself — not a 
realistic bank rules engine. The comparison illustrates the limitations of 
static thresholds conceptually, but is not a fair benchmark against 
production AML systems.

**Bottom line:** the recall improvement is real *within PaySim's synthetic 
environment*. Real-world deployment would require validation on 
non-synthetic transaction data and comparison against a realistic 
rule-based baseline.

### Prerequisites for production deployment
- Validation on non-synthetic, real transaction data with diverse fraud 
  typologies and edge cases not present in simulation
- A realistic, multi-layered rules baseline for fair comparison (rather 
  than a synthetic placeholder column)
- Feature drift monitoring — the top predictive features 
  (`errorBalanceOrig`, `isAccountWiped`, `errorBalanceDest`) are tightly 
  coupled to PaySim's specific fraud-generation logic and would need 
  continuous monitoring as real fraud typologies evolve
