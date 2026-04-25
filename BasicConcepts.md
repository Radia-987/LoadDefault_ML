

## The core thing you're doing in any ML project

You have a table of data. Each row is a person. Each column is something you know about them. You want to teach a computer to look at those columns and guess one thing you don't know yet — will this person default?

That's it. Everything else is just solving problems that get in the way of doing that cleanly.

---

## What we learned from looking at the data — and what it meant

### Problem 1 — Missing values

When a column has missing values, most ML algorithms crash or give wrong answers. You have two choices:

**Delete those rows** — bad idea when you have 29,731 missing incomes. You'd lose 20% of your data.

**Fill them with something reasonable** — called imputation. The standard choice is the median (not the mean) because the mean gets pulled by extreme values. If most people earn $4,000/month but one person earns $500,000, the mean becomes misleading. The median is just the middle value — unaffected by extremes.

**Rule to remember:** Always use median for filling missing values in financial/skewed data. Use mean only when data is normally distributed (bell curve shaped).

---

### Problem 2 — The 96 and 98 values in late payment columns

This is something only EDA reveals. You'd never know without looking at the unique values.

When you printed the unique values of the late payment columns you saw: `[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 96, 98]`

96 and 98 are **sentinel codes** — a convention banks use meaning "we don't have this data". They are not real values. Someone was not actually 96 months late on a payment.

**What happens if you leave them in:** The model sees 96 and thinks "this person has catastrophically bad payment history" and weights that feature extremely heavily. Every prediction gets distorted.

**Rule to remember:** Always print unique values of integer columns during EDA. Any value that looks like it doesn't belong (96, 98, 999, -1, 9999) is probably a sentinel code meaning missing or unknown. Replace with 0 or NaN depending on context.

---

### Problem 3 — Outliers in continuous columns

`RevolvingUtilizationOfUnsecuredLines` had values like 50,000. `DebtRatio` had values like 329,664.

**Why this breaks models:** Most ML algorithms learn by looking at how features relate to the outcome. If 99.9% of people have utilization between 0 and 1 but one person has 50,000, the model spends most of its capacity trying to handle that one person. The scale of the numbers distorts everything.

**Two approaches depending on what the column means:**

If there's a **known physical limit** (utilization must be 0–1 because it's a percentage) → cap at that limit. Domain knowledge beats statistics here.

If there's **no known limit** (income can theoretically be anything) → cap at the 99th percentile. This removes the top 1% of extreme values while keeping real variation.

**Rule to remember:** For every continuous column, ask yourself "does this number have a real-world maximum?" If yes, cap there. If no, cap at 99th percentile.

---

### Problem 4 — Class imbalance (the most important one)

Only 6.7% of people defaulted. 93.3% didn't.

**Why this is a problem:** If you train a model on this raw data, the easiest thing for it to learn is "just predict nobody defaults — you'll be right 93.3% of the time." It gets 93% accuracy while being completely useless.

**Accuracy is a lying metric when classes are imbalanced.** This is why you used AUC-ROC instead.

**AUC-ROC explained simply:** Imagine randomly picking one defaulter and one non-defaulter. AUC is the probability the model gives the defaulter a higher risk score than the non-defaulter. AUC of 0.87 means the model correctly ranks them 87% of the time. A random guess would be 0.50. A perfect model would be 1.0.

**Two ways to handle imbalance — and why we chose one over the other:**

SMOTE (what we tried first) — creates fake synthetic defaulter rows to balance the classes artificially. We removed it because with XGBoost it actually hurt — SMOTE made the class ratio 1:1 so `scale_pos_weight` saw ratio=1 and did nothing.

`scale_pos_weight=13.96` (what we kept) — tells XGBoost internally "treat each defaulter as if they were 14 people." No fake data, just reweighting. XGBoost handles this natively and it works better.

**Rule to remember:** For tree-based models like XGBoost, use `scale_pos_weight = majority_count / minority_count`. For other models use class_weight='balanced'. Only use SMOTE if you're using a model that has no built-in imbalance handling.

---

### Problem 5 — The threshold problem

Every classifier outputs a probability between 0 and 1. You then need to decide: above what probability do I call it a "default"? That cutoff is the threshold.

The default everyone uses is 0.5. It's almost always wrong for imbalanced data.

**Think about it from a business perspective:** Which is worse — approving a loan to someone who defaults (you lose money), or rejecting a loan from someone who would have paid it back (you lose a customer)? For banks, the first one is much worse. So you want to catch more defaulters even if it means flagging some good customers for manual review.

Lowering the threshold catches more defaulters (higher recall) but also flags more good customers as risky (lower precision). The F1 score balances these two, so finding the threshold with the best F1 is a principled way to make that tradeoff.

Your best threshold was 0.59 — meaning the model needs to be 59% confident someone will default before flagging them.

**Rule to remember:** Always tune the threshold after training. Never just use 0.5. For fraud/default/medical diagnosis (where missing a positive case is expensive) always search for the threshold that maximises F1 or recall depending on the business requirement.

---

### Problem 6 — Why XGBoost and not something simpler

Logistic Regression is linear — it draws a straight line to separate defaulters from non-defaulters. Real data rarely separates cleanly along a straight line.

XGBoost builds hundreds of decision trees sequentially. Each tree learns from the mistakes of the previous one. The final prediction is a weighted combination of all trees. This captures complex nonlinear relationships — for example "young people with high utilization AND at least one late payment are very high risk" is a three-way interaction that logistic regression handles poorly.

Your results confirmed this: after fixing `scale_pos_weight`, XGBoost (0.8686) beat Logistic Regression (0.8545).

**Rule to remember:** Always train a simple baseline (Logistic Regression) first. If your complex model doesn't beat it, something is wrong with your complex model — not the data.

---

### Problem 7 — Why SHAP and not just feature importance

XGBoost has built-in feature importance — it tells you which features were used most across all trees. But it can't tell you *how* a feature affects any specific person's prediction.

SHAP answers a different question: "for this specific applicant, how much did each feature contribute to pushing their score above or below the average?"

This is the difference between:

"Credit utilization is generally important" (feature importance)

vs

"This specific person's 94% credit utilization added 0.8 to their log-odds of defaulting, which is the single biggest reason they were flagged" (SHAP)

For a bank, the second one is what matters. You can't tell a customer "your application was rejected because credit utilization is generally important." You have to explain their specific case.

**Rule to remember:** Feature importance tells you about the model globally. SHAP tells you about individual predictions. Always use SHAP when explainability of individual decisions matters.

---

## The general rules for any future ML project

When you see a column with only 0/1 values — that's a binary flag. Don't scale it, don't cap it, don't fill missing values with median (fill with mode — the most common value, which will be 0 or 1). Never treat it as continuous.

When you see a column with a small set of integers (0, 1, 2, 3) — check if it's truly numeric or secretly categorical. Late payments being 0–10 is genuinely numeric (more is worse). Something like "region code 1, 2, 3, 4" is categorical pretending to be numeric — needs different handling.

When you see extreme skew in a histogram (huge spike at zero, long tail to the right) — that column needs capping before training. The model will overfit to the tail.

When your model has high accuracy but bad recall on the minority class — you have an imbalance problem. Accuracy is lying to you. Switch to AUC-ROC as your metric immediately.

When your complex model performs the same or worse than logistic regression — check your preprocessing first. 90% of the time the bug is in the data, not the model.