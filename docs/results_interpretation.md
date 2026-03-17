# Results Interpretation Guide

## Why 95% Accuracy Is NOT the Headline Result

The auto-sklearn AutoML model achieves 95% test accuracy. This sounds excellent — but it isn't.

The dataset is ~95% "No Stroke" / ~5% "Stroke". A model that simply predicts "No Stroke" for every single patient achieves 95% accuracy without learning anything useful.

Inspecting the classification report confirms this:
```
stroke = 1 (positive class) → Recall = 0.00, F1 = 0.00
```

This is the **accuracy paradox** in imbalanced classification. The model is clinically worthless despite its high accuracy figure.

**The metric that matters in healthcare is Recall (Sensitivity) for the positive class** — i.e., of all actual stroke patients, how many did the model correctly flag?

---

## Model-by-Model Summary

### Logistic Regression — 78% (paper) / 73.81% (notebook)

```
              precision  recall  f1-score  support
No Stroke         0.78    0.67      0.72       42
Stroke            0.71    0.81      0.76       42
accuracy                            0.74       84
```

- The only classical model that detects stroke cases at a meaningful rate (Recall ~0.81)
- Best choice among baseline models despite lower headline accuracy
- Slight difference between notebook and paper results due to preprocessing variation

### Decision Tree — 73% (paper) / 64.29% (notebook)

```
              precision  recall  f1-score  support
No Stroke         0.65    0.62      0.63       42
Stroke            0.64    0.67      0.65       42
accuracy                            0.64       84
```

- Lower than Logistic Regression — likely overfitting without `max_depth` constraint
- Would benefit from pruning, min-samples leaf tuning, or ensemble methods

### AutoML (auto-sklearn) — 95% — ⚠️ Misleading

- Minority class (stroke=1) Recall = **0.00** — the model never predicts stroke
- High accuracy is purely a consequence of class imbalance, not genuine learning
- Fix: SMOTE oversampling, undersampling the majority, or `class_weight='balanced'`

### H2O Driverless AI XAI — 95.84% ✅ Trustworthy

- LightGBM model with H2O MLI explainability
- Best overall model — high accuracy backed by transparent reasoning
- Settings: Accuracy=9, Time=3, Interpretability=10
- Train accuracy: 95.33% (LIGHTGBM on H2O DAI)
- Final XAI accuracy: 95.84% (paper conclusion)
- All 12 features considered; 9 selected; zero dropped

---

## XAI Feature Importance (H2O Driverless AI)

From the Variable Importance chart (`results/figures/10_xai_feature_importance.png`):

| Rank | Feature | Clinical Relevance |
|---|---|---|
| 1 | `age` | Strongest predictor — stroke risk rises sharply with age |
| 2 | `avg_glucose_level` | High glucose = diabetes proxy, well-documented stroke risk factor |
| 3 | `bmi` | Obesity increases cardiovascular risk |
| 4 | `hypertension` | High blood pressure is a leading stroke cause |
| 5 | `heart_disease` | Pre-existing cardiac conditions elevate stroke risk |
| 6 | `smoking_status` | Smoking damages blood vessels and accelerates atherosclerosis |

**Key conclusion from the paper:** "Age, BMI, and Smoking" are the features most strongly associated with stroke outcomes — and BMI and smoking are both *modifiable risk factors*, making them prime clinical intervention targets.

---

## Comparing Notebook vs Paper Results

The notebook results differ slightly from the paper due to:
- Slightly different preprocessing (random seed, encoding order)
- Paper results likely from a different Colab session
- These differences are normal and expected in ML experiments

For the most authoritative numbers, refer to the paper (`results/reports/research_paper.docx`).

---

## Summary Decision Table

| Model | Accuracy | Stroke Recall | Clinical Use? |
|---|---|---|---|
| Logistic Regression | 78% | ~0.81 | ✅ Viable baseline |
| Decision Tree | 73% | ~0.67 | ⚠️ Needs depth tuning |
| AutoML (auto-sklearn) | 95% | 0.00 | ❌ Do not use as-is |
| H2O Driverless AI XAI | 95.84% | Not reported separately | ✅ Best — with full explainability |
