import zipfile
import pandas as pd

zip_path=r"C:\Users\student\OneDrive - University of Southampton\Desktop\AML Portfolio\archive.zip"
z = zipfile.ZipFile(zip_path, 'r')
df = pd.read_csv(z.open(z.namelist()[0]))
print("Loaded successfully! Dataset shape:", df.shape)

df.groupby('type')['isFraud'].agg(['count', 'sum', 'mean'])
pd.crosstab(df['isFraud'], df['isFlaggedFraud'])
df.head()


# 1. Total fraud count vs rule-flagged count
total_fraud = df['isFraud'].sum()
rule_flagged = df[df['isFraud'] == 1]['isFlaggedFraud'].sum()

print(f"Total Fraud Cases: {total_fraud:,}")
print(f"Rule Flagged Fraud: {rule_flagged:,}")
print(f"Rule Catch Rate (Recall): {(rule_flagged / total_fraud) * 100:.2f}%")

# 2. Total money stolen vs total money caught by the rule
total_fraud_val = df[df['isFraud'] == 1]['amount'].sum()
rule_caught_val = df[(df['isFraud'] == 1) & (df['isFlaggedFraud'] == 1)]['amount'].sum()

print(f"Total Fraud Volume: ${total_fraud_val:,.2f}")
print(f"Volume Protected by Rule: ${rule_caught_val:,.2f}")
print(f"Volume Missed by Rule: ${total_fraud_val - rule_caught_val:,.2f}")

#visualisation 1
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Define the output folder and PDF filename
output_dir = r"C:\Users\student\OneDrive - University of Southampton\Desktop\AML Portfolio"
output_pdf_path = os.path.join(output_dir, "legacy_rule_confusion_matrix.pdf")

# 2. Build the confusion matrix crosstab
conf_matrix = pd.crosstab(
    df['isFraud'],
    df['isFlaggedFraud'],
    rownames=['Actual Label'],
    colnames=['Legacy Rule Flagged']
)

conf_matrix.index = ['Legitimate (0)', 'Fraud (1)']
conf_matrix.columns = ['Not Flagged (0)', 'Flagged (1)']

# 3. Setup the figure layout
fig, ax = plt.subplots(figsize=(10, 8))

# 4. Generate heatmap
sns.heatmap(
    conf_matrix,
    annot=True,
    fmt=',',
    cmap='Blues',
    cbar=False,
    annot_kws={"size": 18, "weight": "bold"},
    ax=ax
)

# 5. Styling and labels
plt.title('Baseline Performance: Legacy Rule-Based System', fontsize=18, pad=20, weight='bold')
plt.xlabel('Prediction (Legacy Rule Flagged)', fontsize=14, labelpad=12)
plt.ylabel('Ground Truth (Actual Label)', fontsize=14, labelpad=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12, rotation=0)

# 6. Add annotation callout for False Negatives
ax.text(
    0.5, 1.25,
    'FALSE NEGATIVES (Missed Fraud):\n99.8% of financial crime undetected',
    ha='center', va='center',
    bbox=dict(boxstyle="round,pad=0.5", fc="#d9534f", ec="#c9302c", lw=2, alpha=0.95),
    fontsize=13, color='white', weight='bold'
)

plt.tight_layout()

# 7. Save automatically as PDF
plt.savefig(output_pdf_path, format='pdf', dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Chart saved successfully as PDF to:\n{output_pdf_path}")




#task 2

import pandas as pd
import numpy as np

print("Engineering AML features...")

# 1. Filter to high-risk transaction types only (TRANSFER and CASH_OUT)
df_clean = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
print(f"Dataset filtered: {len(df_clean):,} high-risk transactions remaining.")

# 2. Feature: Origin Balance Error (Mathematical discrepancy at sender)
# In a normal transaction: oldbalanceOrg - amount == newbalanceOrig
# Therefore, error = newbalanceOrig + amount - oldbalanceOrg
df_clean['errorBalanceOrig'] = df_clean['newbalanceOrig'] + df_clean['amount'] - df_clean['oldbalanceOrg']

# 3. Feature: Destination Balance Error (Mathematical discrepancy at recipient)
# In a normal transaction: oldbalanceDest + amount == newbalanceDest
# Therefore, error = oldbalanceDest + amount - newbalanceDest
df_clean['errorBalanceDest'] = df_clean['oldbalanceDest'] + df_clean['amount'] - df_clean['newbalanceDest']

# 4. Feature: Account Wiping Indicator
# Flags whether the sender's account was drained completely to zero
df_clean['isAccountWiped'] = ((df_clean['oldbalanceOrg'] > 0) & 
                              (df_clean['newbalanceOrig'] == 0)).astype(int)

# 5. Feature: Hour of the Day (Cyclical pattern from 'step')
# Step 1 = Hour 1, so (step % 24) maps transactions into a 24-hour cycle
df_clean['hourOfDay'] = df_clean['step'] % 24

# 6. Drop non-predictive metadata (Transaction IDs)
# 'nameOrig' and 'nameDest' are random IDs with high cardinality
# 'isFlaggedFraud' was the failed legacy rule
features_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
df_clean.drop(columns=features_to_drop, inplace=True)

# 7. One-Hot Encode transaction 'type' (TRANSFER vs CASH_OUT)
df_clean = pd.get_dummies(df_clean, columns=['type'], drop_first=True)

print("\n=== Feature Engineering Complete ===")
print("New Data Columns:", list(df_clean.columns))
print(f"Final shape for modeling: {df_clean.shape}")

#task 3 Machine learning XGBoost
import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "install", "xgboost", "scikit-learn"])

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score, roc_auc_score
from xgboost import XGBClassifier

print("Preparing train/test split...")

# 1. Separate Features (X) and Target (y)
X = df_clean.drop(columns=['isFraud'])
y = df_clean['isFraud']

# 2. Stratified Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Calculate imbalance weight ratio (Negative cases / Positive cases)
ratio = (len(y_train) - sum(y_train)) / sum(y_train)
print(f"Calculated scale_pos_weight ratio: {ratio:.2f}")

# 4. Initialize and Train XGBoost Classifier
print("Training XGBoost model (this takes ~10-20 seconds)...")
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=ratio,
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)
print("Model training complete!\n")

# 5. Predict on Test Set
y_pred = xgb_model.predict(X_test)
y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

# 6. Output Evaluation Metrics
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

# Ensure variables from Step 3 are present
try:
    _ = xgb_model, X_test, y_test, df
except NameError:
    print("Error: Required variables (xgb_model, X_test, y_test, or raw df) not found. Please rerun Step 3 first.")
    # Stop script here
    import sys; sys.exit(0)

print("Constructing Precision-Recall Visualisation...")

# 1. Define Output Path
output_dir = r"C:\Users\student\OneDrive - University of Southampton\Desktop\AML Portfolio"
output_pdf_path = os.path.join(output_dir, "aml_model_operational_tradeoff.pdf")

# 2. Get Model Prediction Probabilities for class 1 (Fraud)
y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

# 3. Calculate PR Curve metrics for XGBoost Model
precision_xgb, recall_xgb, thresholds = precision_recall_curve(y_test, y_pred_proba)
pr_auc_xgb = average_precision_score(y_test, y_pred_proba)

# 4. Calculate PR Baseline of the Legacy isFlaggedFraud Rule
# (Recall is 0.2%, Precision is almost always 100% since only 16 ever triggered)
total_fraud = df['isFraud'].sum()
rule_flagged_correct = df[(df['isFraud'] == 1) & (df['isFlaggedFraud'] == 1)].shape[0]
rule_flagged_incorrect = df[(df['isFraud'] == 0) & (df['isFlaggedFraud'] == 1)].shape[0]

recall_rule = rule_flagged_correct / total_fraud
# Handle edge case where rule flags nothing (though it flags 16 in PaySim)
precision_rule = rule_flagged_correct / (rule_flagged_correct + rule_flagged_incorrect) if (rule_flagged_correct + rule_flagged_incorrect) > 0 else 0

# -----------------------------------------------------------------
# 5. Start Plotting (PDF Vector Graphics)
# -----------------------------------------------------------------
# Using a higher DPI for crisp output when saving
fig, ax = plt.subplots(figsize=(12, 9), dpi=300)

# 6. Plot XGBoost PR Curve
# We remove the first element of thresholds to keep lengths matching if needed, 
# but P/R arrays from curve function already match.
ax.plot(recall_xgb, precision_xgb, color='#4e73df', lw=4, label=f'XGBoost ML Model (PR-AUC: {pr_auc_xgb:.3f})')

# 7. Plot Baseline (A 'dummy classifier' that predicts No Fraud would be at y = fraud_ratio)
# In filtered data (df_clean), fraud ratio is ~0.3%
fraud_ratio_filtered = y_test.sum() / len(y_test)
ax.axhline(y=fraud_ratio_filtered, color='#d9534f', linestyle='--', lw=2, label=f'No-Skill Baseline (Ratio: {fraud_ratio_filtered:.3f})')

# 8. Plot the Legacy Rule Performance as a single fixed point
# We plot this slightly 'higher' if precision is exactly 1.0 just so it's visible.
# But rule flags so few that precision is high.
ax.scatter([recall_rule], [precision_rule], color='tomato', s=150, zorder=10, label=f'Legacy "isFlaggedFraud" Rule (Recall: {recall_rule*100:.2f}%)')

# 9. Stylization and Annotation
plt.title('AML Model Operational Trade-off (Precision vs Recall)', fontsize=22, pad=25, weight='bold')
plt.xlabel('Recall (Fraud Catch Rate)', fontsize=16, labelpad=15)
plt.ylabel('Precision (Alert Relevancy Rate)', fontsize=16, labelpad=15)
plt.xticks(np.arange(0, 1.1, 0.1), fontsize=13)
plt.yticks(np.arange(0, 1.1, 0.1), fontsize=13)
plt.legend(loc='lower center', fontsize=12, frameon=True, edgecolor='grey', bbox_to_anchor=(0.5, 0.05), ncol=1)
plt.grid(True, linestyle='--', color='grey', alpha=0.5)

# 10. Add illustrative callout for how to read the chart
arrow_props = dict(facecolor='black', edgecolor='black', width=1, headwidth=8, headlength=10, shrink=0.05)

# Recall arrow
ax.annotate('To increase catch rate (Recall), we accept lower alert accuracy (Precision)', 
             xy=(0.99, 0.5), xytext=(0.6, 0.6),
             arrowprops=arrow_props, fontsize=11, ha='center')

# Legacy Rule Callout
ax.annotate('Legacy Rule only catches <0.2% of Fraud', 
             xy=(recall_rule + 0.02, precision_rule - 0.01), xytext=(0.3, 0.3),
             arrowprops=arrow_props, fontsize=11, color='tomato')

plt.tight_layout()

# -----------------------------------------------------------------
# 11. Save automatically as PDF
# -----------------------------------------------------------------
plt.savefig(output_pdf_path, format='pdf', bbox_inches='tight', dpi=300)
# Closes the figure immediately to free memory
plt.close(fig)

print(f"Operational chart saved successfully as PDF to:\n{output_pdf_path}")
print("=== Model Performance vs Test Set ===")
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
print(f"PR-AUC (Avg Precision): {average_precision_score(y_test, y_pred_proba):.4f}\n")

print("=== Detailed Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['Legitimate (0)', 'Fraud (1)'], digits=4))

print("=== Confusion Matrix ===")
print(pd.crosstab(y_test, y_pred, rownames=['Actual'], colnames=['Predicted']))

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# 1. Output path
output_dir = r"C:\Users\student\OneDrive - University of Southampton\Desktop\AML Portfolio"
output_pdf_path = os.path.join(output_dir, "aml_feature_importance.pdf")

# 2. Extract feature importances from XGBoost
importance = xgb_model.feature_importances_
feature_names = X.columns

# 3. Create DataFrame and sort
feat_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
}).sort_values(by='Importance', ascending=True)

# 4. Plot Horizontal Bar Chart
fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color='#2b5c8f', edgecolor='black', alpha=0.85)

# Add values on top of bars
for bar in bars:
    width = bar.get_width()
    ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
            va='center', ha='left', fontsize=11, weight='bold')

plt.title('XGBoost Feature Importance: AML Fraud Drivers', fontsize=16, pad=15, weight='bold')
plt.xlabel('Relative Importance (Gain / Weight)', fontsize=12, labelpad=10)
plt.ylabel('Engineered Feature', fontsize=12, labelpad=10)
plt.xlim(0, max(feat_df['Importance']) * 1.15)
plt.grid(axis='x', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(output_pdf_path, format='pdf', bbox_inches='tight', dpi=300)
plt.close(fig)

print(f"Feature importance chart saved successfully as PDF to:\n{output_pdf_path}")

