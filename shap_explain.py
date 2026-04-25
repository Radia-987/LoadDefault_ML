# shap_explain.py

import shap
import joblib
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load model and feature names from your actual saved files
xgb        = joblib.load('data/xgb_model.pkl')
feat_names = joblib.load('data/feature_names.pkl')

# Load processed data — run preprocess.py first if this errors
X_train, X_test, y_train, y_test, feature_names = joblib.load('data/processed.pkl')

X_test_df = pd.DataFrame(X_test, columns=feat_names)

print("Building SHAP explainer...")
explainer  = shap.TreeExplainer(xgb)
shap_values = explainer(X_test_df)

# Plot 1 — Global beeswarm (which features matter most overall)
plt.figure()
shap.summary_plot(shap_values, X_test_df, show=False)
plt.tight_layout()
plt.savefig('shap_summary.png', bbox_inches='tight')
plt.show()
print("Saved shap_summary.png")

# Plot 2 — Bar chart of mean absolute SHAP
plt.figure()
shap.summary_plot(shap_values, X_test_df, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig('shap_bar.png', bbox_inches='tight')
plt.show()
print("Saved shap_bar.png")

# Plot 3 — Waterfall for one high-risk person
probs = xgb.predict_proba(X_test_df)[:, 1]
high_risk = np.where(probs > 0.80)[0]

if len(high_risk) > 0:
    idx = high_risk[0]
    plt.figure()
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig('shap_waterfall.png', bbox_inches='tight')
    plt.show()
    print(f"Saved shap_waterfall.png — Person #{idx}, default prob: {probs[idx]:.1%}")
else:
    print("No one above 0.80 threshold — lowering to 0.60")
    high_risk = np.where(probs > 0.60)[0]
    idx = high_risk[0]
    shap.plots.waterfall(shap_values[idx], show=False)
    plt.tight_layout()
    plt.savefig('shap_waterfall.png', bbox_inches='tight')
    plt.show()