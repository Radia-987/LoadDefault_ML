# 3_train.py

import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, classification_report,
    RocCurveDisplay, confusion_matrix, ConfusionMatrixDisplay, f1_score
)
from xgboost import XGBClassifier

os.makedirs('data', exist_ok=True)

X_train, X_test, y_train, y_test, feature_names = joblib.load('data/processed.pkl')

# --- Baseline ---
scaler = StandardScaler()
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(scaler.fit_transform(X_train), y_train)
lr_preds = lr.predict_proba(scaler.transform(X_test))[:, 1]
lr_auc = roc_auc_score(y_test, lr_preds)
print(f"Logistic Regression AUC-ROC: {lr_auc:.4f}")

# --- XGBoost with proper class weight ---
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
scale = n_neg / n_pos
print(f"\nClass ratio (scale_pos_weight): {scale:.2f}")
# Should now be ~13-14, not 1.0

xgb = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.02,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=1,
    reg_alpha=0.1,
    reg_lambda=1,
    scale_pos_weight=scale,
    eval_metric='auc',
    early_stopping_rounds=30,
    random_state=42
)

xgb.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50
)

xgb_preds = xgb.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_preds)
print(f"\nXGBoost AUC-ROC: {xgb_auc:.4f}")

# --- Find best threshold ---
thresholds = np.arange(0.1, 0.6, 0.01)
f1_scores = [f1_score(y_test, (xgb_preds >= t).astype(int)) for t in thresholds]
best_threshold = thresholds[np.argmax(f1_scores)]
print(f"Best threshold: {best_threshold:.2f}")
print(f"Best F1: {max(f1_scores):.4f}")

final_preds = (xgb_preds >= best_threshold).astype(int)
print("\nClassification Report:")
print(classification_report(y_test, final_preds, target_names=['No Default', 'Default']))

# --- Save ---
joblib.dump(xgb, 'data/xgb_model.pkl')
joblib.dump(feature_names, 'data/feature_names.pkl')
joblib.dump(best_threshold, 'data/threshold.pkl')
print("All saved to data/")

# --- Plots ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
RocCurveDisplay.from_predictions(y_test, lr_preds, name=f'LR (AUC={lr_auc:.3f})', ax=axes[0])
RocCurveDisplay.from_predictions(y_test, xgb_preds, name=f'XGBoost (AUC={xgb_auc:.3f})', ax=axes[0])
axes[0].plot([0,1],[0,1],'k--')
axes[0].set_title('ROC Curves')

cm = confusion_matrix(y_test, final_preds)
ConfusionMatrixDisplay(cm, display_labels=['No Default','Default']).plot(ax=axes[1], colorbar=False)
axes[1].set_title(f'Confusion Matrix (threshold={best_threshold:.2f})')

plt.tight_layout()
plt.savefig('model_performance.png')
plt.show()