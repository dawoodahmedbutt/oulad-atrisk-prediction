# Student Early Warning System — OULAD

A time-aware machine learning pipeline for identifying at-risk online university students using weekly engagement and assessment snapshots.

## Overview

Online courses often lose students to failure or withdrawal before tutors have enough evidence to intervene. This project uses the Open University Learning Analytics Dataset (OULAD) to build a weekly early-warning workflow that combines:

- **Pass/fail risk classification** for identifying students who may need support.
- **Final-score regression** for estimating later-course academic performance.
- **Student clustering** for defining intervention-oriented engagement archetypes.

The pipeline is designed around week-by-week snapshots. For any prediction week `t`, features use only information available up to week `t`, reducing leakage from future engagement or assessment outcomes.

## Dataset

The project is based on the [Open University Learning Analytics Dataset](https://analyse.kmi.open.ac.uk/open_dataset), which contains student demographics, registrations, assessments, course metadata, and virtual learning environment (VLE) activity.

| Fact | Value |
| --- | --- |
| Raw OULAD tables | 7 |
| Unique students | 25,516 |
| Weekly snapshots | 579,438 |
| Engineered features | 99 |
| Week range | 0–38 |
| Outcome distribution | Distinction 9.3% · Pass 37.9% · Fail 21.6% · Withdrawn 31.2% |

Approximately 11% of withdrawals occurred before day 0, limiting behavioural early-warning signals for those cases.

## Key Results

### Classification

Models are trained on weekly snapshots across four feature-set experiments (engagement only → full realistic). Group-aware train/test splits prevent the same student appearing in both train and test.

| Model | ROC-AUC week 0 | ROC-AUC week 15 |
| --- | ---: | ---: |
| Random Forest baseline | ≈ 0.68 | ≈ 0.90+ |
| XGBoost (Optuna-tuned) | ≈ 0.70 | ≈ 0.92 |

Assessment progress features (`cumulative_weighted_score_assess`, `max_possible_final_score_assess`) are the dominant predictors from mid-course onward.

### Score Regression

| Model | R² week 0 | R² week 38 |
| --- | ---: | ---: |
| Ridge | lower | lower |
| Random Forest | ≈ 0.17 | ≈ 0.89 |

### K-Means Student Segmentation

The engagement+academic K-Means feature set (best silhouette: **0.392** with k=5 on trajectory features) produces the most actionable intervention groups:

| Cluster | Students | Share | Pass rate | Key indicators |
| --- | ---: | ---: | ---: | --- |
| At Risk (Dropout) #1 | 5,576 | 21.9% | 16.4% | 349 clicks, 10.8 score, 4.2 days inactive |
| At Risk (Dropout) #2 | 4,631 | 18.1% | 19.4% | 335 clicks, 11.1 score, 1.2 days inactive |
| Struggling Despite Effort | 1,273 | 5.0% | 40.7% | 1,425 clicks, 92 clicks/week, 11.7 score |
| Baseline Learners | 4,494 | 17.6% | 84.3% | 1,491 clicks, 44 clicks/week, 70.3 avg score |
| Efficient Learner | 6,415 | 25.1% | 85.5% | 1,355 clicks, 39 clicks/week, 74.0 avg score |
| High Performer #1 | 345 | 1.4% | 89.0% | 9,281 clicks, 274 clicks/week, 77.3 avg score |
| High Performer #2 | 2,782 | 10.9% | 94.6% | 4,545 clicks, 126 clicks/week, 83.7 avg score |

Risk distribution (engagement+academic): Critical 40% · High 5% · Low 55%.

### DBSCAN Comparison

DBSCAN was explored as an alternative to K-Means but produced one dominant cluster plus noise across all parameter settings, making it unsuitable for intervention triage where every student must receive a group assignment.

## Tech Stack

- Python 3.12
- pandas · NumPy
- scikit-learn
- XGBoost · Optuna
- matplotlib · seaborn · yellowbrick
- JupyterLab

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data Setup

Download OULAD from the [official dataset page](https://analyse.kmi.open.ac.uk/open_dataset) and place the CSV files in `data/raw/`:

```text
data/raw/
├── assessments.csv
├── courses.csv
├── studentAssessment.csv
├── studentInfo.csv
├── studentRegistration.csv
├── studentVle.csv
└── vle.csv
```

Raw CSV files are excluded by `.gitignore`.

## Running the Analysis

Run the notebooks in order. Each notebook handles its own prerequisite checks.

| Step | Notebook | Purpose |
| ---: | --- | --- |
| 1 | `notebooks/01_eda_raw_data.ipynb` | Explore raw tables, outcome distributions, missingness, and leakage risks |
| 2 | `notebooks/02_data_preparation.ipynb` | Build the weekly feature store (outputs `data/processed/ews_feature_store.csv`) |
| 3 | `notebooks/03_clustering_kmeans.ipynb` | K-Means student segmentation — runs `src/add_clustering_features.py` automatically |
| 4 | `notebooks/04_clustering_dbscan.ipynb` | DBSCAN comparison — runs `src/add_clustering_features.py` automatically |
| 5 | `notebooks/05_classifier_baseline.ipynb` | Logistic Regression and Random Forest pass/fail baselines |
| 6 | `notebooks/06_xgb_classification.ipynb` | XGBoost pass/fail classifier with Optuna tuning |
| 7 | `notebooks/07_regressor.ipynb` | Ridge, Random Forest, and XGBoost score regressors |
| 8 | `notebooks/08_roc_comparison.ipynb` | Baseline vs XGBoost ROC-AUC comparison (requires steps 5 & 6 first) |

> **Note:** Notebooks 3 and 4 automatically call `src/add_clustering_features.py` on first run to produce `ews_feature_store_extra.csv`. Notebook 8 reads CSV outputs from notebooks 5 and 6, so run those first.

## Project Structure

```text
.
├── data/
│   └── raw/                              # OULAD CSV files (ignored by git)
├── notebooks/
│   ├── 01_eda_raw_data.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_clustering_kmeans.ipynb
│   ├── 04_clustering_dbscan.ipynb
│   ├── 05_classifier_baseline.ipynb
│   ├── 06_xgb_classification.ipynb
│   ├── 07_regressor.ipynb
│   └── 08_roc_comparison.ipynb
├── src/
│   └── add_clustering_features.py        # Adds extra engagement features for clustering
├── reports/                              # Generated figures and tables (ignored by git)
├── .gitignore
├── README.md
└── requirements.txt
```

## Contributors

| Name | GitHub |
| --- | --- |
| Eleni Michala | [@Elenimichala55](https://github.com/Elenimichala55) |
| Mert Fidan | [@mertfidan715](https://github.com/mertfidan715) |
| Bharmnoor Brar | [@brbrar](https://github.com/brbrar) |
| Oliver Chandler | [@ollie-chandler](https://github.com/ollie-chandler) |
| Natcharee Kitrueangphatchara | [@Natchareek](https://github.com/Natchareek) |
| Wasim Hoque | — |
| Dawood Butt | [@dawoodahmedbutt](https://github.com/dawoodahmedbutt) |
