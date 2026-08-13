# Loan Approval Prediction

A machine learning project to predict whether a loan application will be approved based on applicant demographics, financial profile, employment details, and credit history.

## Dataset
- ~1 million loan application records
- Binary target: `Loan_Approved` (Yes/No)
- Mix of numerical and categorical features

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
EDA was performed using **YData Profiling** to understand:
- Data types and feature distributions
- Missing values
- Correlations and multicollinearity
- Class imbalance
- Potential data quality issues

📊 **EDA Report:** `loan_approval_eda.html` generated using YData Profiling. The report title is *Loan Approval Dataset EDA*.

### 2. Data Preprocessing
- Train-test split
- Missing value handling
- One-hot encoding for categorical variables
- Feature scaling for numerical variables
- Class imbalance handling using class weights

### 3. Feature Engineering
Created additional predictive features such as:
- Total Income
- Loan-to-Income Ratio
- Collateral Coverage Ratio

### 4. Feature Selection & Diagnostics
- Point Biserial Correlation
- Information Value (IV)
- Variance Inflation Factor (VIF)

### 5. Modeling
Models explored:
- Logistic Regression (Baseline)
- Class-Weighted Logistic Regression
- Regularized Logistic Regression
- XGBoost
- Balanced Bagging Classifier

## Evaluation Metrics
Models were evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

## Repository Structure

```text
├── Credit_approval_project.ipynb
├── loan_approval_eda.html
├── README.md
└── data/
```

## Tools & Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Imbalanced-learn
- YData Profiling
- Matplotlib
- Seaborn

## Objective

Build an interpretable and robust classification model that can accurately identify loan approval outcomes while maintaining strong predictive performance on an imbalanced dataset.