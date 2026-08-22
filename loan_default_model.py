"""
Loan Default Prediction Model
------------------------------
Goal: Predict whether a borrower will default (Charged Off) or repay
(Fully Paid) a loan, using historical Lending Club data.

Author: [Your Name]
Dataset: Lending Club loan data (396,030 loans, 2007-2016)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import joblib

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
df = pd.read_csv('lending_club_loan_two.csv')
print(f"Raw data shape: {df.shape}")


# ============================================================
# STEP 2: CLEAN DATA
# ============================================================

# Drop columns that are messy free-text or not useful for modeling
df = df.drop(columns=['emp_title', 'title', 'address'])

# Keep only the two loan outcomes we care about
df = df[df['loan_status'].isin(['Fully Paid', 'Charged Off'])]

# Create our target variable: 1 = defaulted, 0 = fully repaid
df['default'] = df['loan_status'].map({'Fully Paid': 0, 'Charged Off': 1})
df = df.drop(columns=['loan_status'])

# Convert "term" from text ("36 months") to a number (36)
df['term'] = df['term'].str.strip().str.replace(' months', '').astype(int)

# Convert "emp_length" from text ("10+ years") to a number (10)
emp_map = {
    '< 1 year': 0, '1 year': 1, '2 years': 2, '3 years': 3, '4 years': 4,
    '5 years': 5, '6 years': 6, '7 years': 7, '8 years': 8, '9 years': 9,
    '10+ years': 10
}
df['emp_length'] = df['emp_length'].map(emp_map)
df['emp_length'] = df['emp_length'].fillna(df['emp_length'].median())

# Fill remaining missing numeric values with the median (typical) value
for col in ['mort_acc', 'revol_util', 'pub_rec_bankruptcies']:
    df[col] = df[col].fillna(df[col].median())

print(f"Missing values after cleaning: {df.isnull().sum().sum()}")
print(f"Overall default rate: {df['default'].mean():.1%}")


# ============================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================

# Drop grade/sub_grade: these are Lending Club's OWN risk assessment,
# already baked in. Using them would cause data leakage (the model would
# just repeat their existing risk score instead of learning real patterns).
# Also drop issue_d: not something you'd know at the time of a real decision.
df = df.drop(columns=['grade', 'sub_grade', 'issue_d'])

# Convert earliest_cr_line (e.g. "Jun-1990") into a useful number:
# years of credit history
df['earliest_cr_line'] = pd.to_datetime(df['earliest_cr_line'], format='%b-%Y')
df['credit_history_years'] = 2016 - df['earliest_cr_line'].dt.year
df = df.drop(columns=['earliest_cr_line'])

# One-hot encode remaining category columns
# (turns e.g. home_ownership into separate 0/1 columns per category)
cat_cols = ['home_ownership', 'verification_status', 'purpose',
            'initial_list_status', 'application_type']
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print(f"Final feature set shape: {df.shape}")


# ============================================================
# STEP 4: TRAIN / TEST SPLIT
# ============================================================

X = df.drop(columns=['default'])
y = df['default']

# 80% of loans to train on, 20% held back to fairly test on
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training on {len(X_train):,} loans, testing on {len(X_test):,} loans")


# ============================================================
# STEP 5: SCALE FEATURES
# ============================================================

# Puts all features on a similar numeric scale so the model doesn't
# accidentally weight income more just because it's a bigger number
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# STEP 6: TRAIN THE MODEL
# ============================================================

# class_weight='balanced' tells the model to pay extra attention to
# defaults, since they're only ~20% of the data (minority class)
model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)


# ============================================================
# STEP 7: EVALUATE THE MODEL
# ============================================================

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

auc = roc_auc_score(y_test, y_pred_proba)
print(f"\nAUC-ROC: {auc:.3f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=['Fully Paid', 'Charged Off']))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))


# ============================================================
# STEP 8: INSPECT WHAT THE MODEL LEARNED
# ============================================================

weights = pd.DataFrame({
    'feature': X_train.columns,
    'weight': model.coef_[0]
}).sort_values('weight', ascending=False)

print("\nTop 5 features that INCREASE predicted default risk:")
print(weights.head(5).to_string(index=False))
print("\nTop 5 features that DECREASE predicted default risk:")
print(weights.tail(5).to_string(index=False))


# ============================================================
# STEP 9: SAVE MODEL FOR REUSE
# ============================================================

joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel and scaler saved.")
