# Project Overview

## Heart Stroke Prediction using ML & XAI

### Background

Stroke is the second leading cause of death globally (WHO). The heart pumps blood around the body ~100,000 times per day, and a stroke occurs when the blood supply to the brain is interrupted — causing brain cells to begin dying within minutes. According to the American Heart Association, the global prevalence of stroke in 2019 was **101.5 million people**.

Early prediction from patient health data enables timely clinical intervention and can significantly reduce mortality and disability.

---

### Motivation

Traditional ML classifiers (Logistic Regression, Decision Tree) are interpretable but limited in predictive power. AutoML tools (auto-sklearn, H2O Driverless AI) can achieve higher accuracy through automated feature engineering and model search. However, in healthcare, **black-box accuracy is not enough** — clinicians must be able to understand and validate a prediction before acting on it.

This project bridges that gap by combining:
- Classical models as transparent, interpretable baselines
- AutoML for performance maximisation
- **H2O Driverless AI XAI** for full model explainability via Variable Importance, K-LIME, SHAP, surrogate Decision Trees, and Partial Dependence plots

The legal dimension matters too: the EU General Data Protection Regulation (GDPR, 2018) requires that automated decisions be explainable on demand — making XAI not just a nice-to-have but a regulatory requirement in many healthcare AI deployments.

---

### Research Questions

1. Can classical ML models reliably predict stroke risk from structured patient data?
2. Does AutoML meaningfully improve prediction accuracy over hand-crafted baselines?
3. Which clinical features are the strongest predictors of stroke?
4. How can XAI techniques make high-accuracy models trustworthy for healthcare use?

---

### Scope

| In Scope | Out of Scope |
|---|---|
| Binary stroke classification (0/1) | Multi-class severity prediction |
| Tabular structured patient data | Medical imaging / EHR sequences |
| Scikit-learn + AutoML comparison | Deep learning / neural networks |
| Feature importance via XAI | Full causal inference |
| Kaggle benchmark dataset | Clinical trial or hospital EHR data |

---

### Summary of Outcomes

- End-to-end reproducible ML pipeline with 2 notebooks
- 13 result figures covering the full analysis (EDA → models → XAI)
- Honest discussion of the class-imbalance problem and its effect on accuracy metrics
- XAI feature importance identifying **Age, BMI, and smoking** as the top stroke risk factors
- Clear head-to-head comparison: Logistic Regression (78%) vs Decision Tree (73%) vs H2O XAI (95.84%)
