# Loan Default Prediction Model

Predicting whether a borrower will default on a loan, using historical
lending data — built to understand how consumer credit risk models work
in practice.

## Overview

Banks and lenders need to estimate the probability that a borrower will
default *before* approving a loan. This project builds a simplified
version of that process: a logistic regression model trained on 396,030
historical loans to predict default risk from financial and credit
history features.

## Dataset

- **Source:** [Lending Club Loan Data (Kaggle)](https://www.kaggle.com/datasets/sahilnbajaj/lending-club-loan-data?select=lending_club_loan_two.csv)
- **Size:** 396,030 loans, 2007–2016
- **Target:** Loan outcome — Fully Paid (80.4%) vs. Charged Off / defaulted (19.6%)

## Approach

1. **Data cleaning** — removed unusable free-text columns, standardized
   inconsistent formatting (e.g. "36 months" → 36), filled missing values.
2. **Feature engineering** — converted dates into usable features (e.g.
   years of credit history), one-hot encoded categorical variables
   (home ownership, loan purpose, etc.).
3. **Avoided data leakage** — deliberately excluded Lending Club's own
   internal risk grade (`grade`/`sub_grade`) from the model. Including it
   would let the model simply repeat an existing risk score rather than
   learn genuine predictive patterns from raw financial data.
4. **Model** — logistic regression with balanced class weighting (since
   only ~20% of loans in the data defaulted), trained on an 80/20
   train/test split.

## Results

| Metric | Score |
|---|---|
| AUC-ROC | 0.704 |
| Recall (defaults) | 0.63 |
| Precision (defaults) | 0.31 |

The model correctly ranks a random defaulter as riskier than a random
non-defaulter about 70% of the time, and catches 63% of actual defaults
in the test set. Precision is lower by design — the model was tuned
(via balanced class weighting) to prioritize catching more defaults,
accepting more false positives in exchange. This reflects a real
business tradeoff lenders make: the cost of missing a default is
usually higher than the cost of extra scrutiny on a safe borrower.

### Top predictive features

**Increase risk:**
- Debt-to-income ratio (`dti`)
- Interest rate (`int_rate`)
- Loan term length (`term`)

**Decrease risk:**
- Annual income (`annual_inc`)
- Total credit accounts (`total_acc`)

These align with standard credit risk intuition, and were learned
directly from the data rather than manually specified.

## Tech stack

Python, pandas, scikit-learn, NumPy

## How to run

```bash
pip install -r requirements.txt
python loan_default_model.py
```



## Key learning

Building this project reinforced how much of "risk modeling" is really
about ,avoiding leakage, choosing evaluation metrics that reflect real business
tradeoffs (recall vs. precision), and being able to explain a
model performs the way it does
