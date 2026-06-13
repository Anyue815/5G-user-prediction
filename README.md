# 5G User Prediction Project

A machine learning project for predicting 5G user behavior, developed as a group assignment for an Artificial Intelligence course.

## Project Overview

This project aims to predict whether a user will adopt 5G services based on demographic and behavioral features. It includes data preprocessing, feature engineering, baseline modeling, and model optimization.

## Key Results

| Model | AUC Score |
|-------|-----------|
| **XGBoost (Tuned)** | **0.9114** |
| Random Forest (Tuned) | 0.9040 |
| Random Forest (Baseline) | ~0.89 |
| Logistic Regression (Baseline) | ~0.85 |

## Project Structure

```
5G-user-prediction/
├── code/
│   ├── A_EDA/                    # Exploratory Data Analysis
│   │   ├── main.py
│   │   ├── train_cleaned.csv
│   │   └── col_info.json
│   ├── B_5G_project/             # Feature Engineering
│   │   ├── B_feature_engineering.py
│   │   └── train_test_split.pkl
│   ├── C_基线模型_project/       # Baseline Models
│   │   ├── C_baseline_models.py
│   │   ├── logistic_regression.pkl
│   │   └── random_forest.pkl
│   ├── D_XGBoost_调优_project/   # Model Optimization
│   │   ├── xgboost_model.pkl
│   │   ├── best_random_forest.pkl
│   │   └── all_results.json
│   └── 5G_final_demo.ipynb       # Final Demo Notebook
├── figures/                      # Visualization outputs
│   ├── roc_curves_final.png
│   ├── roc_curves_all.png
│   ├── xgb_importance_final.png
│   └── feature_importance_*.png
└── report/                       # Documentation
    ├── 分工.xlsx
    └── *.docx
```

## Workflow

1. **Student A** - Data Preprocessing & EDA
   - Data cleaning → `train_cleaned.csv`
   - Exploratory analysis with visualizations

2. **Student B** - Feature Engineering
   - Feature creation and transformation
   - Train/test split → `train_test_split.pkl`

3. **Student C** - Baseline Models
   - Logistic Regression
   - Random Forest (baseline)

4. **Student D** - Model Optimization
   - XGBoost tuning
   - Random Forest hyperparameter optimization

5. **Student E** - Integration & Documentation
   - Report writing
   - GitHub repository management

## Installation

```bash
pip install -r requirements.txt
```

## Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- seaborn
- jupyter
- joblib

## Usage

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the Jupyter notebook: `jupyter notebook code/5G_final_demo.ipynb`

## Contributors

| Role | Responsibility |
|------|----------------|
| Student A | Data Preprocessing + EDA |
| Student B | Feature Engineering |
| Student C | Logistic Regression + Random Forest |
| Student D | XGBoost + Random Forest Tuning |
| Student E | Report + PPT + GitHub |

## Results Summary

The tuned XGBoost model achieved the best performance with an AUC of **0.9114**, demonstrating strong predictive capability for 5G user adoption. The model benefits significantly from proper feature engineering and hyperparameter tuning.
