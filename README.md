# Loan Default Predictor with SHAP Explainability

An explainable credit risk scoring system built with XGBoost and SHAP. Trained on 150,000 real credit records, the model predicts the probability that a loan applicant will default — and explains exactly why, feature by feature, for every individual prediction. Deployed as an interactive Streamlit dashboard.

Framed for the Pakistan banking context where explainable credit scoring for underbanked populations is an active industry problem.

---

## What this project does

Most credit models are black boxes — they output a score but cannot explain it. This project solves that. For any applicant, the system produces:

- A default probability (0% to 100%)
- A risk classification (Low / Medium / High)
- A SHAP waterfall chart showing exactly which factors drove the prediction up or down
- A plain English summary of the top 3 contributing factors

This makes the model auditable, fair, and explainable to both bank staff and regulators.

---

## Dataset

**Give Me Some Credit** — sourced from Kaggle  
Link: https://www.kaggle.com/competitions/GiveMeSomeCredit/data

| Property | Value |
|---|---|
| Rows | 150,000 applicants |
| Features | 10 financial and behavioural variables |
| Target | `SeriousDlqin2yrs` — 1 = defaulted within 2 years, 0 = did not |
| Default rate | 6.7% (heavily imbalanced) |
| Missing values | MonthlyIncome (29,731 missing), NumberOfDependents (3,924 missing) |

### Features

| Column | Description |
|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | Ratio of credit used to credit available (0 to 1) |
| `age` | Applicant age in years |
| `NumberOfTime30-59DaysPastDueNotWorse` | Times 30–59 days late on payment in last 2 years |
| `DebtRatio` | Monthly debt payments divided by monthly income |
| `MonthlyIncome` | Monthly income in USD |
| `NumberOfOpenCreditLinesAndLoans` | Total open credit lines and loans |
| `NumberOfTimes90DaysLate` | Times 90+ days late on payment |
| `NumberRealEstateLoansOrLines` | Number of real estate loans |
| `NumberOfTime60-89DaysPastDueNotWorse` | Times 60–89 days late on payment in last 2 years |
| `NumberOfDependents` | Number of financial dependents |

---

## Data Issues Found and Fixed

Real-world financial data is messy. The following problems were discovered during EDA and fixed in preprocessing:

| Problem | Discovery Method | Fix Applied |
|---|---|---|
| String `"NA"` in MonthlyIncome and NumberOfDependents | `isnull().sum()` showed 0 missing — but `na_values='NA'` was missing on load | Added `na_values=['NA', 'na', 'N/A', '']` to `read_csv` |
| Late payment columns contain sentinel codes 96 and 98 | `unique()` showed values of 96, 98 — impossible late payment counts | Replaced any value > 10 with 0 (these mean "data unavailable") |
| RevolvingUtilization values in the thousands | `max()` showed 50,000+ — should be 0 to 1 by definition | Capped at 1.0 using domain knowledge |
| DebtRatio values like 329,664 | `describe()` showed absurd max | Capped at 99th percentile |
| Missing income filled before capping | Wrong order caused inflated median | Reordered: cap outliers first, then fill NaN with median |

---

## Model Performance

| Metric | Logistic Regression (baseline) | XGBoost (final model) |
|---|---|---|
| AUC-ROC | 0.8545 | 0.8686 |
| Best threshold | — | 0.59 |
| Default recall | — | 69% |
| Default precision | — | 27% |
| Overall accuracy | — | 86% |

**Why AUC-ROC and not accuracy:** With only 6.7% defaulters, a model that predicts "nobody defaults" achieves 93.3% accuracy while being completely useless. AUC-ROC measures whether the model correctly ranks a random defaulter above a random non-defaulter — a fair metric for imbalanced data.

**Why threshold = 0.59:** The default 0.5 threshold was suboptimal. A threshold search across 0.10 to 0.60 found that 0.59 maximises the F1 score — balancing catching real defaulters against false alarms.

**Why scale_pos_weight = 13.96:** XGBoost was told the class ratio explicitly (13.96 non-defaulters per defaulter) so it internally weights minority class examples more heavily during training. SMOTE was tried and removed because it set the ratio to 1:1, making this parameter useless.

---

## Project Structure

```
LoanDefault/
│
├── data/
│   ├── cs-training.csv          ← raw dataset from Kaggle (not committed to git)
│   ├── processed.pkl            ← cleaned train/test splits (generated)
│   ├── xgb_model.pkl            ← trained XGBoost model (generated)
│   ├── feature_names.pkl        ← column names in correct order (generated)
│   └── threshold.pkl            ← optimal decision threshold (generated)
│
├── eda.py                       ← exploratory data analysis and visualisations
├── preprocess.py                ← data cleaning, fixing, train/test split
├── train.py                     ← model training, evaluation, threshold tuning
├── shap_explain.py              ← SHAP explainability plots
├── app.py                       ← Streamlit interactive dashboard
└── README.md
```

**Note:** `cs-training.csv` and all `.pkl` files are not committed to the repository. Download the dataset from Kaggle and run the scripts in order to regenerate them.

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/loan-default-predictor.git
cd loan-default-predictor
```

### 2. Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn shap streamlit matplotlib seaborn joblib
```

### 4. Download the dataset
Download `cs-training.csv` from https://www.kaggle.com/competitions/GiveMeSomeCredit/data and place it in the `data/` folder.

### 5. Run scripts in order
```bash
python eda.py            # explore data, generate distribution plots
python preprocess.py     # clean data, save processed.pkl
python train.py          # train model, save xgb_model.pkl and threshold.pkl
python shap_explain.py   # generate SHAP plots
streamlit run app.py     # launch the interactive dashboard
```

The dashboard opens automatically at `http://localhost:8501`

---

## SHAP Explainability

SHAP (SHapley Additive exPlanations) explains individual predictions by assigning each feature a contribution value — how much it pushed the probability up or down from the average.

Three visualisations are generated:

**Beeswarm plot** — shows the impact of every feature across all 30,000 test applicants. Each dot is one person. Position shows direction of impact, colour shows their raw feature value. Reveals that credit utilization and late payment history are the dominant risk signals.

**Bar chart** — shows mean absolute SHAP value per feature. A simpler global view of feature importance ranked by average impact.

**Waterfall plot** — shows one specific high-risk applicant. Starting from the population average (1.6% default rate), each bar shows how each feature moved that person's score up or down to reach their final probability. Makes individual decisions fully explainable.

### Key insight from SHAP analysis

The model learned the same thing credit bureaus have known for decades: **payment history dominates everything else**. A single 60–89 day late payment contributes more to default risk than income, debt ratio, and number of dependents combined. Age (younger = higher risk) and credit utilization are the next strongest signals.

---

## App Features

The Streamlit dashboard allows any user to:

- Input an applicant's financial details using sliders and number inputs
- Get an instant default probability and risk classification
- See a SHAP waterfall chart explaining the prediction
- Read a plain English summary of the top 3 contributing factors

Risk bands are dynamically tied to the model's optimal threshold (0.59):
- **Low** — probability below 0.30 (half the threshold)
- **Medium** — probability between 0.30 and 0.59 (manual review recommended)
- **High** — probability above 0.59 (model predicts default)

---

## Why This Project Matters

Pakistan's banking sector is actively working to extend credit to underbanked populations — people with limited formal credit history. Traditional scoring models either exclude these applicants entirely or make opaque decisions they cannot explain.

An explainable model like this one allows a loan officer to show an applicant exactly why they were flagged, which features they should improve to become creditworthy, and that the decision was based on their financial behaviour — not arbitrary factors. That transparency builds trust and supports fairer lending decisions.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| pandas | Data loading and manipulation |
| scikit-learn | Preprocessing, train/test split, Logistic Regression, metrics |
| XGBoost | Final classification model |
| SHAP | Explainability — global and individual prediction analysis |
| Streamlit | Interactive web dashboard |
| matplotlib / seaborn | Visualisations |
| joblib | Saving and loading model artifacts |

---

## Results Summary

> XGBoost with `scale_pos_weight=13.96` and decision threshold tuned to 0.59 achieves AUC-ROC of 0.8686 on 30,000 held-out test applicants. The model correctly identifies 69% of real defaulters while maintaining 86% overall accuracy. SHAP analysis confirms the model relies on economically meaningful signals — payment history, credit utilization, and age — rather than spurious correlations.
