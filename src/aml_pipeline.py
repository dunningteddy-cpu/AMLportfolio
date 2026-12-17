"""End-to-end AML / fraud detection pipeline on the PaySim synthetic dataset.

Run:
    python src/aml_pipeline.py --data data/archive.zip

What it does
    1. Loads PaySim (CSV or zip) and measures the legacy rule baseline (isFlaggedFraud).
    2. Engineers ledger-based AML features on TRANSFER and CASH_OUT transactions.
    3. Splits chronologically (train -> validation -> test by `step`), which is
       closer to real deployment than a random split.
    4. Compares four models: legacy rule, logistic regression, XGBoost on raw
       fields, XGBoost on raw + engineered features.
    5. Picks the alert threshold on the validation set (target recall), then reports
       precision, recall and analyst workload on the untouched test set.
    6. Saves charts, metrics.json and results.md to the output folder.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
RISKY_TYPES = ["TRANSFER", "CASH_OUT"]
RAW_FEATURES = [
    "step", "amount", "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest", "type_TRANSFER",
]
ENGINEERED_FEATURES = [
    "errorBalanceOrig", "errorBalanceDest", "isAccountWiped",
    "amountToBalanceRatio", "destWasEmpty", "logAmount", "hourOfDay",
]
BLUE, RED = "#2b5c8f", "#d9534f"


# --------------------------------------------------------------------------- data
def load_data(path: Path) -> pd.DataFrame:
    """Read the PaySim CSV, either directly or from inside a zip archive."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            member = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(member) as f:
                return pd.read_csv(f)
    return pd.read_csv(path)


def legacy_rule_metrics(df: pd.DataFrame) -> dict:
    """Performance of PaySim's built-in isFlaggedFraud rule over all transactions."""
    fraud = df["isFraud"] == 1
    flagged = df["isFlaggedFraud"] == 1
    tp = int((fraud & flagged).sum())
    fp = int((~fraud & flagged).sum())
    total_fraud = int(fraud.sum())
    return {
        "total_transactions": int(len(df)),
        "total_fraud": total_fraud,
        "fraud_rate": total_fraud / len(df),
        "flagged": tp + fp,
        "true_positives": tp,
        "recall": tp / total_fraud,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "fraud_value_total": float(df.loc[fraud, "amount"].sum()),
        "fraud_value_caught": float(df.loc[fraud & flagged, "amount"].sum()),
    }


# ----------------------------------------------------------------------- features
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep TRANSFER and CASH_OUT (the only types containing fraud) and add features."""
    d = df[df["type"].isin(RISKY_TYPES)].copy()
    # Ledger logic: a clean debit satisfies newbalanceOrig = oldbalanceOrg - amount.
    d["errorBalanceOrig"] = d["newbalanceOrig"] + d["amount"] - d["oldbalanceOrg"]
    d["errorBalanceDest"] = d["oldbalanceDest"] + d["amount"] - d["newbalanceDest"]
    d["isAccountWiped"] = ((d["oldbalanceOrg"] > 0) & (d["newbalanceOrig"] == 0)).astype(int)
    d["amountToBalanceRatio"] = d["amount"] / (d["oldbalanceOrg"] + 1.0)
    d["destWasEmpty"] = ((d["oldbalanceDest"] == 0) & (d["amount"] > 0)).astype(int)
    d["logAmount"] = np.log1p(d["amount"])
    d["hourOfDay"] = d["step"] % 24  # PaySim step = 1 hour
    d["type_TRANSFER"] = (d["type"] == "TRANSFER").astype(int)
    return d


def chronological_split(d: pd.DataFrame, train=0.70, val=0.15):
    """Split by time: oldest 70% of steps train, next 15% validate, last 15% test."""
    lo, hi = d["step"].quantile([train, train + val]).to_numpy()
    tr, va, te = d[d["step"] <= lo], d[(d["step"] > lo) & (d["step"] <= hi)], d[d["step"] > hi]
    return tr, va, te


# ------------------------------------------------------------------------ models
def fit_xgb(Xtr, ytr, Xva, yva) -> XGBClassifier:
    spw = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1)
    model = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.1, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=30, random_state=SEED, n_jobs=-1,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model


def fit_logreg(Xtr, ytr) -> object:
    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    return model.fit(Xtr, ytr)


def choose_threshold(y_val, p_val, target_recall: float) -> float:
    """Highest threshold that still reaches the target recall on the validation set."""
    _, recall, thr = precision_recall_curve(y_val, p_val)
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def evaluate(y, p, threshold, amount) -> dict:
    pred = p >= threshold
    tp = int(((pred) & (y == 1)).sum())
    fp = int(((pred) & (y == 0)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": threshold,
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "alerts": tp + fp,
        "alerts_per_true_fraud": (tp + fp) / tp if tp else float("inf"),
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fraud_value_caught_pct": float(amount[pred & (y == 1)].sum() / amount[y == 1].sum()),
    }


# ------------------------------------------------------------------------- charts
def plot_rule_baseline(df, out: Path):
    cm = pd.crosstab(df["isFraud"], df["isFlaggedFraud"]).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0)
    cm.index, cm.columns = ["Legitimate", "Fraud"], ["Not flagged", "Flagged"]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title("Baseline: PaySim legacy rule (isFlaggedFraud)", weight="bold")
    ax.set_xlabel("Rule output"); ax.set_ylabel("Actual label")
    fig.tight_layout(); fig.savefig(out / "01_legacy_rule_baseline.png", dpi=200); plt.close(fig)


def plot_pr_curves(y_te, probs: dict, rule: dict, out: Path):
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = ["#f0ad4e", "#5cb85c", BLUE]
    for (name, p), c in zip(probs.items(), colours):
        prec, rec, _ = precision_recall_curve(y_te, p)
        ax.plot(rec, prec, lw=2.5, color=c,
                label=f"{name} (PR-AUC {average_precision_score(y_te, p):.3f})")
    ax.scatter([rule["recall"]], [rule["precision"]], s=90, color="black", zorder=5,
               label="Legacy rule (single operating point)")
    ax.axhline(y_te.mean(), ls="--", color="grey", lw=1, label="No-skill baseline")
    ax.set_xlabel("Recall (share of fraud caught)"); ax.set_ylabel("Precision (alert relevance)")
    ax.set_title("Precision-recall on the held-out test period", weight="bold")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(out / "02_precision_recall.png", dpi=200); plt.close(fig)


def plot_confusion(m: dict, out: Path):
    cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                      index=["Legitimate", "Fraud"], columns=["Not flagged", "Flagged"])
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax,
                annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(f"XGBoost at validation-chosen threshold ({m['threshold']:.3f})", weight="bold")
    ax.set_xlabel("Model output"); ax.set_ylabel("Actual label")
    fig.tight_layout(); fig.savefig(out / "03_confusion_matrix_test.png", dpi=200); plt.close(fig)


def plot_importance(model, features, out: Path):
    imp = pd.Series(model.feature_importances_, index=features).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color=BLUE)
    ax.set_title("XGBoost feature importance (gain)", weight="bold")
    ax.set_xlabel("Relative importance"); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "04_feature_importance.png", dpi=200); plt.close(fig)


# --------------------------------------------------------------------------- main
def fmt_table(results: dict) -> str:
    cols = ["pr_auc", "roc_auc", "precision", "recall", "alerts", "alerts_per_true_fraud"]
    head = "| Model | PR-AUC | ROC-AUC | Precision | Recall | Alerts | Alerts per fraud caught |\n"
    head += "|---|---|---|---|---|---|---|\n"
    rows = ""
    for name, m in results.items():
        v = [m.get(c) for c in cols]
        rows += (f"| {name} | " + " | ".join(
            "-" if x is None else (f"{x:,.0f}" if c == "alerts" else f"{x:.3f}")
            for x, c in zip(v, cols)) + " |\n")
    return head + rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="PaySim .csv or .zip")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--target-recall", type=float, default=0.95,
                    help="Recall the alert threshold must reach on validation data")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(args.data)
    print(f"  {len(df):,} transactions, {int(df['isFraud'].sum()):,} fraud")

    rule_all = legacy_rule_metrics(df)
    plot_rule_baseline(df, args.out)

    d = engineer_features(df)
    train, val, test = chronological_split(d)
    print(f"  split by time -> train {len(train):,} | validation {len(val):,} | test {len(test):,}")
    y = {k: v["isFraud"].to_numpy() for k, v in {"tr": train, "va": val, "te": test}.items()}
    full = RAW_FEATURES + ENGINEERED_FEATURES

    print("Training models...")
    lr = fit_logreg(train[RAW_FEATURES], y["tr"])
    xgb_raw = fit_xgb(train[RAW_FEATURES], y["tr"], val[RAW_FEATURES], y["va"])
    xgb_full = fit_xgb(train[full], y["tr"], val[full], y["va"])

    models = {
        "Logistic regression (raw)": (lr, RAW_FEATURES),
        "XGBoost (raw fields)": (xgb_raw, RAW_FEATURES),
        "XGBoost (raw + engineered)": (xgb_full, full),
    }
    amount_te = test["amount"].to_numpy()
    probs_te, results = {}, {}

    # legacy rule on the same test period, for a like-for-like comparison
    rule_te = test["isFlaggedFraud"].to_numpy().astype(float)
    results["Legacy rule (isFlaggedFraud)"] = evaluate(y["te"], rule_te, 0.5, amount_te)
    for name, (m, feats) in models.items():
        p_va = m.predict_proba(val[feats])[:, 1]
        thr = choose_threshold(y["va"], p_va, args.target_recall)
        p_te = m.predict_proba(test[feats])[:, 1]
        results[name] = evaluate(y["te"], p_te, thr, amount_te)
        probs_te[name] = p_te
        print(f"  {name:32s} PR-AUC {results[name]['pr_auc']:.3f} | "
              f"precision {results[name]['precision']:.3f} | recall {results[name]['recall']:.3f}")

    plot_pr_curves(y["te"], probs_te, results["Legacy rule (isFlaggedFraud)"], args.out)
    plot_confusion(results["XGBoost (raw + engineered)"], args.out)
    plot_importance(xgb_full, full, args.out)

    payload = {
        "target_recall_on_validation": args.target_recall,
        "legacy_rule_full_dataset": rule_all,
        "test_period_results": results,
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
    }
    (args.out / "metrics.json").write_text(json.dumps(payload, indent=2, default=float))
    (args.out / "results.md").write_text(fmt_table(results))
    print(f"\nDone. Charts, metrics.json and results.md saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
