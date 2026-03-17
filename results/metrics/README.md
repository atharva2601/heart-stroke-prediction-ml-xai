# Metrics

Classification reports and model comparison data from the analysis.

| File | Description |
|---|---|
| `model_comparison.csv` | Side-by-side accuracy table for all models (notebook + paper values) |
| `logistic_regression_report.txt` | Full classification report for Logistic Regression (notebook output) |
| `decision_tree_report.txt` | Full classification report for Decision Tree (notebook output) |
| `automl_report.txt` | auto-sklearn leaderboard + classification report + H2O DAI summary |

## Key Numbers

| Model | Accuracy | Source |
|---|---|---|
| Logistic Regression | 78% (paper) / 73.81% (notebook) | `logistic_regression_report.txt` |
| Decision Tree | 73% (paper) / 64.29% (notebook) | `decision_tree_report.txt` |
| AutoML (auto-sklearn) | 95.00% — ⚠️ minority recall = 0.00 | `automl_report.txt` |
| H2O Driverless AI XAI | 95.84% | `automl_report.txt` (paper section) |

> See `docs/results_interpretation.md` for a full explanation of why the 95% AutoML figure is misleading.
