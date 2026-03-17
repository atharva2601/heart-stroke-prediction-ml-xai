# Contributing

Thanks for your interest in improving this project! All contributions are welcome — bug fixes, new experiments, documentation, or visualizations.

## How to Contribute

### 1. Fork & Clone
```bash
git clone https://github.com/atharva-patel/heart-stroke-prediction-ml-xai.git
cd heart-stroke-prediction-ml-xai
```

### 2. Create a branch
```bash
git checkout -b feature/your-feature-name
# or: git checkout -b fix/your-fix-description
```

### 3. Make your changes, then commit
```bash
git add .
git commit -m "feat: add SHAP waterfall plots for individual patients"
git push origin feature/your-feature-name
```

### 4. Open a Pull Request
Open a PR against `main` with a clear description of what changed and why.

---

## Guidelines

**Code (src/):** PEP 8, clear variable names, docstrings on all functions, small focused commits.

**Notebooks:** Clear all outputs before committing (`Cell → All Output → Clear`). Use markdown cells to explain each section. Number new notebooks sequentially: `03_your_topic.ipynb`.

**Results:** Add new figures to `results/figures/` with numbered names (e.g. `14_shap_summary.png`). Add new metrics to `results/metrics/`. Update `README.md` if results change.

**Dependencies:** Add any new packages to `requirements.txt` with a version pin.

---

## Ideas for Contribution

- SMOTE / class-weight experiments to fix class imbalance
- SHAP waterfall, beeswarm, or dependency plots
- ROC-AUC / PR-AUC curves
- Cross-validation experiments
- Streamlit or Gradio prediction app
- Docker / devcontainer setup

---

## Questions?

Open a GitHub Issue or reach out via email: [atharva.pce19@sot.pdpu.ac.in](mailto:atharva.pce19@sot.pdpu.ac.in)
