# 1_eda.py

import pandas as pd
import matplotlib.pyplot as plt

# IMPORTANT: na_values='NA' catches the string "NA" in MonthlyIncome and NumberOfDependents
df = pd.read_csv('data/cs-training.csv', index_col=0, na_values='NA')

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDefault rate:\n", df['SeriousDlqin2yrs'].value_counts(normalize=True))

# Check suspicious columns
print("\nRevolvingUtilization max:", df['RevolvingUtilizationOfUnsecuredLines'].max())
print("DebtRatio max:", df['DebtRatio'].max())
print("NumberOfTime30-59 unique values:", sorted(df['NumberOfTime30-59DaysPastDueNotWorse'].dropna().unique()))
print("NumberOfTimes90DaysLate unique:", sorted(df['NumberOfTimes90DaysLate'].dropna().unique()))
print("NumberOfTime60-89 unique:", sorted(df['NumberOfTime60-89DaysPastDueNotWorse'].dropna().unique()))

# Plot distributions
features = [
    'RevolvingUtilizationOfUnsecuredLines',
    'age',
    'NumberOfTime30-59DaysPastDueNotWorse',
    'DebtRatio',
    'MonthlyIncome',
    'NumberOfOpenCreditLinesAndLoans'
]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.flatten(), features):
    # Clip to 99th percentile just for visualization
    cap = df[col].quantile(0.99)
    df[col].clip(upper=cap).hist(ax=ax, bins=40, color='steelblue', edgecolor='white')
    ax.set_title(col, fontsize=9)

plt.tight_layout()
plt.savefig('feature_distributions.png')
plt.show()