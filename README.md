# 🧠 Heart Stroke Prediction using Machine Learning & Explainable AI (XAI)

<p align="center">
  <img src="assets/repo_banner.png" alt="Project Banner" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-1.2+-orange?logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/AutoML-auto--sklearn-green" />
  <img src="https://img.shields.io/badge/XAI-H2O%20Driverless%20AI-purple" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen" />
</p>

> **Research Paper:** *"Comparing Machine Learning Algorithm Accuracy with Explainable AI for Heart Stroke Prediction"*  
> Atharva Patel · Dept. of Computer Science & Engineering · Pandit Deendayal Energy University, Gandhinagar, India

---

## 📌 Project Overview

This project builds an end-to-end machine learning pipeline to predict **heart stroke risk** from patient health records. It goes beyond simple classification by integrating **Explainable AI (XAI)** to understand *which features most strongly drive stroke risk* — making the model trustworthy for real-world healthcare applications.

### 🎯 Goals
- Compare classical ML models (Logistic Regression, Decision Tree) against AutoML pipelines
- Identify the most influential clinical features using H2O Driverless AI's XAI framework
- Demonstrate that **interpretability is as important as accuracy** in medical AI

---

## 📊 Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle — Healthcare Stroke Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) |
| **File** | `data/raw/healthcare-dataset-stroke-data.csv` |
| **Records** | 5,110 patient entries |
| **Features** | 12 input features + 1 binary target |
| **Target** | `stroke` — `0` = No Stroke, `1` = Stroke |
| **Class Imbalance** | ~95% No Stroke / ~5% Stroke (severely imbalanced) |
| **Train / Test Split** | 80% / 20% |

### Feature Descriptions

| Feature | Type | Description |
|---|---|---|
| `age` | Numerical | Patient age (range: 0.08 – 82) |
| `gender` | Categorical | ~58% Female, ~41% Male, 1 Other |
| `hypertension` | Binary | 0 = No (~90%), 1 = Yes (~10%) |
| `heart_disease` | Binary | 0 = No (~95%), 1 = Yes (~5%) |
| `ever_married` | Categorical | ~66% Yes, ~34% No |
| `work_type` | Categorical | Private / Self-employed / Govt / Children / Never worked |
| `Residence_type` | Categorical | ~51% Urban, ~49% Rural |
| `avg_glucose_level` | Numerical | Average blood glucose (non-normal distribution) |
| `bmi` | Numerical | Body mass index (~3% missing values) |
| `smoking_status` | Categorical | Never smoked / Formerly smoked / Smokes / Unknown |

> **Note:** The dataset is not included due to Kaggle licensing. Download it from the [Kaggle link](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place it at `data/raw/healthcare-dataset-stroke-data.csv`.

---

## 🏗️ Project Pipeline

<p align="center">
  <img src="assets/workflow_diagram.png" alt="Workflow Diagram" width="80%"/>
</p>

| Step | Description |
|---|---|
| **1. Data Collection** | 5,110 patient records from Kaggle Healthcare Stroke dataset |
| **2. Preprocessing** | Null-value removal (BMI ~3%), categorical encoding, 80/20 split |
| **3. EDA** | Class distribution, correlation heatmap, age & BMI distributions |
| **4. Classical ML** | Logistic Regression + Decision Tree Classifier |
| **5. AutoML** | auto-sklearn automated model search & hyperparameter tuning |
| **6. XAI** | H2O Driverless AI — Variable Importance, K-LIME, SHAP, surrogate Decision Tree |
| **7. Evaluation** | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |

---

## 📈 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | Source |
|---|---|---|---|---|---|
| Logistic Regression | **78%** | 0.75 | 0.74 | 0.74 | Research paper |
| Decision Tree | **73%** | 0.64 | 0.64 | 0.64 | Research paper |
| AutoML (auto-sklearn) | **95%** | — | 0.00* | — | Notebook |
| **H2O Driverless AI XAI** | **95.84%** | — | — | — | Research paper |

> ⚠️ **Important — The 95% AutoML figure is misleading.** The auto-sklearn model predicts "no stroke" for every patient. Because ~95% of patients have no stroke, this scores 95% accuracy while completely failing to detect any stroke cases (Recall = 0.00 for the positive class). This is the classic **accuracy paradox** in imbalanced classification.  
>  
> The meaningful result is **H2O Driverless AI at 95.84%**, which uses LightGBM with settings: `Accuracy=9, Time=3, Interpretability=10`, achieves 95.33% train accuracy, and provides full explainability via MLI charts.

---

### 📊 Visual Results

<table>
  <tr>
    <td align="center"><b>Class Distribution</b><br><img src="results/figures/01_class_distribution.png" width="340"/></td>
    <td align="center"><b>Missing Values Analysis</b><br><img src="results/figures/02_missing_values.png" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>Correlation Heatmap</b><br><img src="results/figures/03_correlation_heatmap.png" width="340"/></td>
    <td align="center"><b>Age Distribution by Stroke</b><br><img src="results/figures/04_age_distribution.png" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>BMI Distribution by Stroke</b><br><img src="results/figures/05_bmi_distribution.png" width="340"/></td>
    <td align="center"><b>Logistic Regression — Confusion Matrix</b><br><img src="results/figures/06_logreg_confusion_matrix.png" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>Decision Tree — Confusion Matrix</b><br><img src="results/figures/07_decision_tree_confusion_matrix.png" width="340"/></td>
    <td align="center"><b>Model Comparison Bar Chart</b><br><img src="results/figures/08_model_comparison_bar_chart.png" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>AutoML Leaderboard (auto-sklearn)</b><br><img src="results/figures/09_automl_leaderboard.png" width="340"/></td>
    <td align="center"><b>XAI Feature Importance (H2O)</b><br><img src="results/figures/10_xai_feature_importance.png" width="340"/></td>
  </tr>
  <tr>
    <td align="center"><b>H2O Model Summary</b><br><img src="results/figures/11_h2o_model_summary.png" width="340"/></td>
    <td align="center"><b>H2O Surrogate Decision Tree</b><br><img src="results/figures/12_h2o_surrogate_decision_tree.png" width="340"/></td>
  </tr>
</table>

---

## 🔑 Key Insights

1. **Age is the #1 predictor** — confirmed by H2O XAI's Variable Importance; older patients are substantially more at risk
2. **BMI and smoking are controllable risk factors** — unlike age, these are clinically actionable
3. **Avg glucose level (diabetes proxy) contributes significantly** — aligns with established medical literature
4. **Class imbalance is the core data challenge** — 95/5 split makes raw accuracy meaningless; Recall for stroke cases is the critical metric
5. **XAI bridges the trust gap** — H2O DAI's MLI charts (Variable Importance, K-LIME, Decision Tree, Partial Dependence) make the model auditable by clinicians

---

## 📁 Repository Structure

```
heart-stroke-prediction-ml-xai/
│
├── 📂 data/
│   ├── raw/                              # Place Kaggle CSV here (not tracked by git)
│   └── processed/                        # Preprocessed outputs (not tracked by git)
│
├── 📂 notebooks/
│   ├── 01_eda_classical_ml.ipynb         # EDA + Logistic Regression + Decision Tree
│   ├── 02_automl_xai.ipynb               # AutoML (auto-sklearn) + XAI walkthrough
│   └── archived/                         # Original raw development notebooks
│
├── 📂 results/
│   ├── figures/                          # 13 result plots (EDA → models → XAI)
│   ├── metrics/                          # Classification reports + model comparison CSV
│   └── reports/
│       ├── final_project_report.docx     # Full project write-up
│       └── research_paper.docx           # Published research paper
│
├── 📂 src/
│   ├── config.py                         # Centralised path configuration
│   ├── data_preprocessing.py             # Preprocessing pipeline functions
│   ├── train_models.py                   # Model training scripts
│   ├── evaluate.py                       # Evaluation & metrics utilities
│   └── utils.py                          # Shared helpers
│
├── 📂 docs/
│   ├── project_overview.md               # Project motivation, scope, research questions
│   ├── methodology.md                    # Detailed technical methodology
│   ├── results_interpretation.md         # How to correctly read the results
│   └── references.md                     # All citations
│
├── 📂 assets/
│   ├── repo_banner.png
│   ├── thumbnail.png
│   └── workflow_diagram.png
│
├── README.md
├── requirements.txt
├── CITATION.cff
├── CONTRIBUTING.md
├── LICENSE
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip

### 1. Clone the repository
```bash
git clone https://github.com/atharva-patel/heart-stroke-prediction-ml-xai.git
cd heart-stroke-prediction-ml-xai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** `auto-sklearn` requires Linux or macOS. On Windows, use WSL2 or run in Google Colab.

### 3. Add the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) and place at:
```
data/raw/healthcare-dataset-stroke-data.csv
```

### 4. Run notebooks in order
```bash
jupyter notebook
```

| Notebook | What it covers |
|---|---|
| `01_eda_classical_ml.ipynb` | Data loading, EDA visualizations, Logistic Regression, Decision Tree |
| `02_automl_xai.ipynb` | AutoML with auto-sklearn, XAI analysis |

---

## 🧰 Tech Stack

| Tool | Purpose |
|---|---|
| `Python 3.9+` | Core language |
| `pandas`, `numpy` | Data manipulation |
| `matplotlib`, `seaborn` | Visualization |
| `scikit-learn` | Classical ML + preprocessing |
| `auto-sklearn` | AutoML pipeline search |
| **H2O Driverless AI** | AutoML + Explainable AI (MLI) |
| `Jupyter Notebook` | Interactive development environment |

---

## 🔭 Future Improvements

- [ ] Apply **SMOTE** or `class_weight='balanced'` to address class imbalance
- [ ] Add **ROC-AUC**, **PR-AUC**, and **MCC** as primary evaluation metrics
- [ ] Add **k-fold cross-validation** for robust performance estimation
- [ ] Generate **SHAP waterfall & beeswarm plots** for individual patient explanations
- [ ] Build a **Streamlit app** for live stroke risk scoring
- [ ] Add **Docker / devcontainer** for fully reproducible environments
- [ ] Explore **Random Forest, XGBoost, LightGBM** as stronger baselines

---

## 📄 Research Paper

This project is based on the following paper:

> **Patel, A.** *Comparing Machine Learning Algorithm Accuracy with Explainable AI for Heart Stroke Prediction.*  
> Department of Computer Science & Engineering, Pandit Deendayal Energy University, Gandhinagar, India.

Full paper: [`results/reports/research_paper.docx`](results/reports/research_paper.docx)

---

## 👤 Author

**Atharva Patel**  
Dept. of Computer Science & Engineering  
Pandit Deendayal Energy University · Gandhinagar, India

[![Email](https://img.shields.io/badge/Email-atharva.pce19%40sot.pdpu.ac.in-red?logo=gmail)](mailto:atharva.pce19@sot.pdpu.ac.in)
[![GitHub](https://img.shields.io/badge/GitHub-Profile-black?logo=github)](https://github.com/atharva-patel)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/atharva-patel)

---

## 📝 Citation

```bibtex
@software{patel2026strokexai,
  author    = {Patel, Atharva},
  title     = {Heart Stroke Prediction using Machine Learning and Explainable AI (XAI)},
  year      = {2026},
  url       = {https://github.com/atharva-patel/heart-stroke-prediction-ml-xai},
  license   = {MIT},
  note      = {Dept. of Computer Science and Engineering,
               Pandit Deendayal Energy University, Gandhinagar, India}
}
```

---

## ⚖️ License

Licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

<p align="center"><i>⭐ Star this repo if it helped you!</i></p>
