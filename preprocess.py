# 2_preprocess.py — SMOTE removed, XGBoost handles imbalance itself

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
import os

os.makedirs('data', exist_ok=True)

df = pd.read_csv('data/cs-training.csv', index_col=0, na_values=['NA', 'na', 'N/A', ''])

# Fix late payment sentinel codes
for col in ['NumberOfTime30-59DaysPastDueNotWorse', 'NumberOfTimes90DaysLate', 'NumberOfTime60-89DaysPastDueNotWorse']:
    df.loc[df[col] > 10, col] = 0

# Fix utilization
df['RevolvingUtilizationOfUnsecuredLines'] = df['RevolvingUtilizationOfUnsecuredLines'].clip(upper=1.0)

# Fix debt ratio
df['DebtRatio'] = df['DebtRatio'].clip(upper=df['DebtRatio'].quantile(0.99))

# Fix income
df['MonthlyIncome'] = df['MonthlyIncome'].clip(upper=df['MonthlyIncome'].quantile(0.99))
df['MonthlyIncome'] = df['MonthlyIncome'].fillna(df['MonthlyIncome'].median())

# Fix dependents
df['NumberOfDependents'] = df['NumberOfDependents'].fillna(df['NumberOfDependents'].median())

# Cap remaining
for col in ['NumberOfOpenCreditLinesAndLoans', 'NumberRealEstateLoansOrLines']:
    df[col] = df[col].clip(upper=df[col].quantile(0.99))

print("Missing values after cleaning:")
print(df.isnull().sum())
assert df.isnull().sum().sum() == 0, "Still has missing values!"

X = df.drop('SeriousDlqin2yrs', axis=1)
y = df['SeriousDlqin2yrs']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
print(f"Default rate in train: {y_train.mean():.3%}")
print(f"No SMOTE — XGBoost will handle imbalance via scale_pos_weight")

# Save raw (no SMOTE) splits
joblib.dump(
    (X_train, X_test, y_train, y_test, X.columns.tolist()),
    'data/processed.pkl'
)
print("\nSaved to data/processed.pkl")