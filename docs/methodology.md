# Methodology

## 1. Problem Definition

Binary classification task: predict whether a patient will experience a stroke (`stroke = 1`) or not (`stroke = 0`) based on 12 clinical and demographic features.

**Core challenge:** The dataset has severe class imbalance — ~95% of patients have no stroke. This makes naive classifiers that always predict "no stroke" appear highly accurate, while contributing zero clinical value.

---

## 2. Dataset & Feature Engineering

**Source:** [Kaggle Healthcare Stroke Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — 5,110 patient records.

### 2.1 Data Distribution (from paper)
- **Gender:** ~58% Female, ~41% Male, 1 person "Other"
- **Age:** Range 0.08 to 82 years
- **Hypertension:** ~90% No / ~10% Yes (imbalanced)
- **Heart disease:** ~95% No / ~5% Yes (imbalanced)
- **Ever married:** ~66% Yes / ~34% No
- **Residence type:** ~51% Urban / ~49% Rural (balanced)
- **BMI:** ~3% missing values
- **Stroke (target):** ~95% No Stroke / ~5% Stroke (severely imbalanced)

### 2.2 Preprocessing Steps
1. **Missing value imputation** — `bmi` has ~201 missing values; imputed using the column median
2. **Categorical encoding** — `gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status` encoded as integer labels or one-hot vectors
3. **Feature scaling** — `age`, `avg_glucose_level`, `bmi` standardised with `StandardScaler`
4. **Train/Test split** — 80% train / 20% test, `random_state=42`

---

## 3. Exploratory Data Analysis (EDA)

Covered in `notebooks/01_eda_classical_ml.ipynb`:

| Figure | Description |
|---|---|
| Class distribution | Visualises severe imbalance (~95% vs ~5%) |
| Missing values heatmap | Confirms BMI as the only column with gaps |
| Correlation heatmap | Linear correlations between all features |
| Age distribution by stroke | Stroke cases skew significantly older |
| BMI distribution by stroke | Slight BMI elevation in stroke cases |

---

## 4. Classical ML Models

### 4.1 Logistic Regression
- Linear binary classifier with L2 regularisation (`C=1.0`)
- Well-suited for tabular data with mixed feature types
- **Result:** 78% accuracy (paper), 73.81% (notebook run)

### 4.2 Decision Tree Classifier
- Non-linear, axis-aligned splits; highly interpretable
- No explicit `max_depth` constraint → some overfitting
- **Result:** 73% accuracy (paper), 64.29% (notebook run)

> Note: the difference between paper and notebook results reflects slightly different preprocessing runs and random seeds.

---

## 5. AutoML — auto-sklearn

`notebooks/02_automl_xai.ipynb` uses `auto-sklearn` to:
- Automatically search over classifiers and preprocessors
- Optimise hyperparameters via Bayesian search
- Build an ensemble of top-performing configurations

**Result:** 95% test accuracy — but minority class (stroke=1) recall = 0.00. The model learned to always predict "no stroke" and exploited the 95% majority class. This is the **accuracy paradox** of imbalanced data. Fixing this requires SMOTE, class weighting, or a cost-sensitive objective.

---

## 6. H2O Driverless AI — XAI

H2O Driverless AI (Aquarium H2O.ai) was used externally and results are documented in `results/reports/research_paper.docx` and `results/reports/final_project_report.docx`.

**Settings used:** Accuracy = 9, Time = 3, Interpretability = 10

**Key outputs:**
- Best model: **LightGBM** (train accuracy 95.33%)
- Final reported XAI accuracy: **95.84%**
- Features selected: 9 out of 12 (zero dropped)
- MLI charts generated: Variable Importance, K-LIME, SHAP, Surrogate Decision Tree, Partial Dependence

**Top feature: `age`** — confirmed as the single most influential predictor. BMI and smoking follow as controllable risk factors.

---

## 7. Evaluation Metrics

All models evaluated using:

| Metric | Why it matters |
|---|---|
| **Accuracy** | Overall correctness — misleading alone for imbalanced data |
| **Precision** | Of predicted stroke cases, how many were real |
| **Recall (Sensitivity)** | Of actual stroke cases, how many were caught — **most critical in healthcare** |
| **F1-Score** | Harmonic mean of precision and recall |
| **Confusion Matrix** | Full breakdown of TP, FP, TN, FN |

---

## 8. Limitations & Future Work

| Limitation | Recommended Fix |
|---|---|
| Severe class imbalance not corrected | Apply SMOTE or `class_weight='balanced'` |
| No cross-validation | Add stratified k-fold CV |
| auto-sklearn compute was limited | Increase time budget, use GPU |
| H2O DAI results from paper (not re-run) | Re-run DAI locally or on cloud and capture fresh outputs |
| No ROC-AUC / PR-AUC reported | Add as primary metrics alongside accuracy |
