# Home Credit Default Risk - Binary Classification

**Objective**: Predict probability of default on home credit loans using machine learning

**Dataset**: 
- Original: 307,511 training records, 48,744 test records, 121 features
- Processed: 215,257 Train (70%), 46,127 Val (15%), 46,127 Test (15%)
- Target: Binary (0=No Default, 1=Default), 8.07% imbalanced

---

## Project Structure

```
DS_Final_Project/
├── notebooks/              # Jupyter notebooks for each phase
│   ├── 01_cleaning.ipynb         # Phase 1: Data cleaning & stratified split
│   ├── 02_eda.ipynb              # Phase 2: Exploratory data analysis
│   ├── 03_features.ipynb         # Phase 3: Feature engineering
│   ├── 04_modeling.ipynb         # Phase 4: Binary classification models
│   └── 05_evaluation.ipynb       # Phase 5: Threshold tuning & leaderboard
├── src/                    # Python modules
│   ├── cleaning.py              # Phase 1 functions
│   ├── eda.py                   # Phase 2 helper functions
│   ├── features.py              # Phase 3 feature engineering
│   ├── models.py                # Phase 4 model fitting
│   ├── evaluation.py            # Phase 5 evaluation helpers
│   └── config.py                # Centralized config
├── data/                   # Raw & cleaned datasets (excluded via .gitignore)
│   ├── application_train.csv
│   ├── application_test.csv
│   ├── HomeCredit_columns_description.csv
│   └── cleaned/
│       ├── train_clean.csv      # 215,257 rows × 92 cols
│       ├── val_clean.csv        # 46,127 rows × 92 cols
│       └── test_clean.csv       # 46,127 rows × 92 cols
├── reports/                # Outputs, tables, and consolidated PDF report
│   ├── DS_Final_Project_Report.pdf
│   ├── leaderboard.csv
│   ├── odds_ratios.csv
│   ├── missing_values_analysis.csv
│   ├── statistical_tests.csv
│   ├── phase4_cv_results.csv
│   ├── top_correlations.csv
│   ├── roc_pr_curves.png
│   └── confusion_matrix.png
├── models/                 # Serialized models (excluded via .gitignore)
│   ├── phase1_cleaned.joblib
│   └── phase4_models.joblib
├── scripts/
│   └── generate_pdf_report.py
├── .gitignore
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Phases

### Phase 1: Data Cleaning (01_cleaning.ipynb)
- **Input**: 307,511 × 121
- **Process**:
  - Stratified 70/15/15 split (by TARGET) BEFORE cleaning
  - Drop columns ≥50% missing (40 dropped)
  - Handle DAYS_EMPLOYED anomaly (365243 = self-employed)
  - Derive AGE_YEARS, EMPLOYED_YEARS from DAYS_* columns
  - Winsorize AMT_INCOME_TOTAL and AMT_CREDIT (1st-99th percentile)
- **Output**: 215,257 × 81 (Train), 46,127 × 81 (Val), 46,127 × 81 (Test)
- **Anti-leakage**: Split before cleaning; statistics computed on Train only

### Phase 2: EDA (02_eda.ipynb)
- **Analysis on Train only**:
  - Class imbalance: 8.07% default rate
  - Categorical default rates (sample sizes included)
  - Continuous distributions by target
  - Top 10 correlations (positive/negative)
  - Statistical tests: Chi-square (categorical), Mann-Whitney U (numeric)
  - Heatmap of top 15 features (rank-biserial effect sizes)

### Phase 3: Feature Engineering (03_features.ipynb)
- **5 Ratio Features Added**:
  1. CREDIT_INCOME_RATIO = AMT_CREDIT / AMT_INCOME_TOTAL
  2. ANNUITY_INCOME_RATIO = AMT_ANNUITY / AMT_INCOME_TOTAL
  3. CREDIT_TERM = AMT_CREDIT / AMT_ANNUITY
  4. EMPLOYED_AGE_RATIO = EMPLOYED_YEARS / AGE_YEARS
  5. INCOME_PER_PERSON = AMT_INCOME_TOTAL / CNT_FAM_MEMBERS

- **Preprocessing Pipeline** (ColumnTransformer):
  - Numeric (77): SimpleImputer(median) → add_indicator → RobustScaler
  - Low-card categorical (11): SimpleImputer(mode) → OneHotEncoder
  - High-card categorical (2): SimpleImputer(mode) → TargetEncoder
  
- **Final Features**: 157 encoded (from 90 input)
- **Anti-leakage**: Preprocessor refitted per CV fold

### Phase 4: Modeling (04_modeling.ipynb)
- **6 Models Trained** (5-fold StratifiedKFold CV):
  1. Logistic (Vanilla): penalty=None
  2. Logistic (L2): tuned C
  3. Logistic (L1): tuned C, solver=saga
  4. Logistic (L2+SMOTE): L2 + SMOTE for imbalance comparison
  5. Decision Tree: tuned max_depth, min_samples_leaf
  6. Random Forest: tuned n_estimators, max_depth, min_samples_leaf

- **Configuration**:
  - All: class_weight='balanced' (addresses 8% imbalance)
  - CV: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  - Scoring: roc_auc
  - OLS diagnostic: 24,881 predictions <0 (11.56%), invalid probabilities

- **Output**: Fitted pipelines (models/phase4_models.joblib), CV results

### Phase 5: Evaluation (05_evaluation.ipynb)
- **Step B**: Threshold tuning on Validation (sweep 0.01-0.99, maximize F1)
- **Step C**: Choose winning LogReg by 5-fold CV ROC-AUC (not test score)
- **Step D**: Evaluate on Test exactly once (no re-tuning)
  - Leaderboard: Model Name, CV ROC-AUC (mean±std), Test ROC-AUC, Precision/Recall/F1@0.50, Precision/Recall/F1@tuned, Log-Loss, Brier
  - Note: Balanced class weights distort probabilities (Log-Loss/Brier worse)
  
- **Step E**: Interpretability
  - Odds ratios: exp(coef) from winning LogReg (top 10 risk-increasing/decreasing)
  - Confusion matrix at tuned threshold
  - ROC/PR curves for all models

---

## Running the Project

### Option 1: Run Individual Notebooks
```bash
jupyter notebook notebooks/01_cleaning.ipynb
jupyter notebook notebooks/02_eda.ipynb
jupyter notebook notebooks/03_features.ipynb
jupyter notebook notebooks/04_modeling.ipynb
jupyter notebook notebooks/05_evaluation.ipynb
```

### Option 2: Generate Consolidated PDF Report
```bash
./venv/Scripts/python.exe scripts/generate_pdf_report.py
```

---

## Dataset Download Instructions
1. Download `application_train.csv`, `application_test.csv`, and `HomeCredit_columns_description.csv` from Google Classroom (GCR) / Kaggle Home Credit Default Risk.
2. Place the raw CSV files under `data/`. Raw CSVs are excluded from version control via `.gitignore`.

---

## Key Results

### Leaderboard (from `reports/leaderboard.csv`)
| Model Name | CV ROC-AUC | Test ROC-AUC | P@0.50 | R@0.50 | F1@0.50 | Tuned Thr | P@tuned | R@tuned | F1@tuned | Log-Loss | Brier Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic (Vanilla) | 0.7403 ± 0.0068 | 0.7491 | 0.1617 | 0.6888 | 0.2619 | 0.67 | 0.2333 | 0.3982 | 0.2942 | 0.5926 | 0.2032 |
| Logistic (L2) | 0.7407 ± 0.0064 | 0.7490 | 0.1615 | 0.6898 | 0.2617 | 0.67 | 0.2324 | 0.3969 | 0.2932 | 0.5931 | 0.2034 |
| Logistic (L1) | 0.6921 ± 0.0048 | 0.7266 | 0.1469 | 0.6941 | 0.2425 | 0.59 | 0.2006 | 0.4208 | 0.2716 | 0.6308 | 0.2202 |
| LogReg L2 + SMOTE | 0.7360 ± 0.0068 | 0.7436 | 0.1619 | 0.6617 | 0.2602 | 0.70 | 0.2399 | 0.3751 | 0.2926 | 0.5814 | 0.1985 |
| Decision Tree | 0.7078 ± 0.0052 | 0.7107 | 0.1517 | 0.6200 | 0.2438 | 0.61 | 0.2033 | 0.3711 | 0.2627 | 0.6173 | 0.2143 |
| Random Forest | 0.7374 ± 0.0058 | 0.7428 | 0.1686 | 0.6399 | 0.2668 | 0.57 | 0.2085 | 0.4372 | 0.2824 | 0.5852 | 0.1988 |

### Datasets
- **data/cleaned/train_clean.csv**: 215,257 rows × 92 cols (90 features + TARGET + SK_ID_CURR)
- **data/cleaned/val_clean.csv**: 46,127 rows × 92 cols
- **data/cleaned/test_clean.csv**: 46,127 rows × 92 cols

### Models
- **phase4_models.joblib**: 6 fitted pipelines (preprocessor + classifier)

### Plots
- **roc_pr_curves.png**: ROC and PR curves for all 6 models on Test
- **confusion_matrix.png**: Confusion matrix for winning model at tuned threshold

---

## Technical Details

### Anti-Leakage Measures
1. ✓ Stratified split (70/15/15) BEFORE any cleaning
2. ✓ All statistics (thresholds, imputation, scaling) computed on Train only
3. ✓ ColumnTransformer refitted inside each CV fold
4. ✓ TargetEncoder uses internal cross-fitting (safe for in-fold use)
5. ✓ Val/Test untouched until Phase 5
6. ✓ Test evaluated exactly once (Step D only)

### Hyperparameter Tuning
- Logistic Regression: C tuned via GridSearchCV (alpha = 1/(2*C) in sklearn 1.10+)
- Decision Tree: max_depth, min_samples_leaf tuned on 4×3 grid
- Random Forest: n_estimators, max_depth, min_samples_leaf tuned on 3×3×2 grid

### Class Imbalance Strategy
- **Default approach**: class_weight='balanced' (all models)
- **Comparison**: SMOTE vs class_weight on L2 LogReg (similar ROC-AUC)
- **Note**: Balanced weights distort probability calibration (Log-Loss inflated)

---

## Requirements
```
pandas
numpy
scikit-learn==1.10.0
imbalanced-learn
scipy
matplotlib
seaborn
joblib
streamlit
```

Install via:
```bash
pip install -r requirements.txt
```

---

## Authors
DS Final Project (Solo Student)

## Course
Binary Classification, Default Risk Prediction

## Date
December 2026
