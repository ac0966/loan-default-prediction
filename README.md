# Loan Default Prediction

A machine learning project that predicts whether a loan applicant is likely to default
on their repayments, using the [Home Credit Default Risk dataset](https://www.kaggle.com/c/home-credit-default-risk)
from Kaggle. Four classification algorithms are compared and evaluated against
business-relevant metrics.

---

## The Business Problem

A retail bank wants to move away from manual loan application reviews toward a
data-driven scoring system. The challenge is a severe class imbalance: only 8% of
applicants actually defaulted, meaning a naive model could achieve 92% accuracy by
approving everyone while being completely useless in practice. The goal is to reliably
identify that 8% while keeping false alarms at a manageable level.

---

## Dataset

**Source:** [Home Credit Default Risk on Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data)

Five of the ten available files are used. Download them and place them in `data/raw/`:

| File | Description |
|---|---|
| `application_train.csv` | Main table with demographics, income, loan details, and the TARGET label. Around 307,000 rows. |
| `bureau.csv` | Credit history from other banks reported to the credit bureau. |
| `previous_application.csv` | History of past loan applications made at Home Credit. |
| `installments_payments.csv` | Repayment history showing scheduled versus actual payments. |
| `credit_card_balance.csv` | Monthly credit card balance and utilisation history. |

---

## Models Compared

| Model | Reason for Testing |
|---|---|
| Logistic Regression | Transparent baseline with fully interpretable coefficients. A regulatory requirement in many financial institutions. |
| Random Forest | Handles non-linearity and noisy features well through ensemble averaging. |
| XGBoost | Sequential boosting captures complex feature interactions. Consistently strong on tabular data. |
| LightGBM | Leaf-wise tree growth makes it faster and more sensitive to rare patterns, directly relevant given the class imbalance. |

---

## Feature Engineering

Over 40 domain-specific features are engineered on top of the 120 raw columns,
including loan affordability ratios, employment stability metrics, combined credit
bureau scores, historical payment behaviour, and credit card utilisation patterns.
Key examples include `CREDIT_INCOME_RATIO`, `EMPLOYMENT_AGE_RATIO`,
`inst_late_payment_rate`, `cc_avg_utilization`, and `EXT_SOURCE_PRODUCT`.

---

## Project Structure

```
loan-default-prediction/
├── README.md
├── requirements.txt
├── environment.yml
├── .gitignore
├── config/
│   └── config.yaml
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── notebooks/
│   └── loan_default_prediction.ipynb
├── data/
│   ├── raw/
│   └── processed/
├── models/
└── plots/
```

---

## How to Run

```bash
git clone https://github.com/YOUR_USERNAME/loan-default-prediction.git
cd loan-default-prediction
conda env create -f environment.yml
conda activate loan-default
jupyter notebook notebooks/loan_default_prediction.ipynb
```

Run all cells from top to bottom. On a standard laptop, setting `n_iter_search` to
10 and using around 120,000 training rows in the notebook completes in 25 to 40
minutes.

---

## Results

Trained on 120,000 rows with 3-fold cross-validation and 10 hyperparameter iterations
per model. The test set below reflects genuine out-of-sample performance on 62,000
held-out applicants.

| Model | ROC-AUC | Recall (Default) | Precision (Default) | F1 (Default) |
|---|---|---|---|---|
| LightGBM | 0.7712 | 0.0495 | 0.5062 | 0.0903 |
| XGBoost | 0.7677 | 0.3722 | 0.2697 | 0.3127 |
| Logistic Regression | 0.7557 | 0.6578 | 0.1698 | 0.2699 |
| Random Forest | 0.7244 | 0.0054 | 0.3600 | 0.0107 |

XGBoost offers the best overall balance with an F1 score of 0.3127. Logistic
Regression delivers the highest recall at 65.78% and the smallest gap between
cross-validation and test performance, making it the most reliable model for
contexts where explainability matters. LightGBM's low recall is a threshold
calibration issue rather than a model failure and improves significantly when the
decision threshold is lowered. Random Forest failed at this task with a recall of
0.0054 and is not recommended for deployment.

Note: Cross-validation scores were artificially inflated due to SMOTE being applied
before rather than inside each fold. The test set scores above are the honest numbers.
This is documented in detail in the notebook.

---

## Known Limitations

SMOTE is applied before cross-validation in the current pipeline, which causes data
leakage and inflated CV scores. Using an `imblearn.Pipeline` to apply SMOTE inside
each fold is the recommended fix. Additionally, results are based on 49% of the
available training data due to hardware constraints, and three supplementary datasets
were excluded. No fairness analysis across demographic groups was conducted.

