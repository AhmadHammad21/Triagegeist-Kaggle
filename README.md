# Triagegeist — AI-Assisted Emergency Triage Acuity Prediction

> Kaggle Hackathon submission for the [Triagegeist competition](https://www.kaggle.com/competitions/triagegeist) by the Laitinen-Fredriksson Foundation.

## Overview

This project builds a clinically-grounded machine learning system that predicts 5-level emergency department triage acuity (1=Immediate → 5=Non-urgent) from patient vitals, demographics, free-text chief complaints, and comorbidity history.

**Results (5-fold OOF cross-validation):**

| Metric | Score |
|--------|-------|
| Accuracy | 99.17% |
| Macro F1 | 98.53% |
| Quadratic Weighted Kappa | 99.59% |

## Repository Structure

```
├── submission_notebook.ipynb   # Main Kaggle submission notebook (end-to-end)
├── eda.ipynb                   # Full exploratory data analysis (12 sections)
├── train_model.py              # Standalone training script with CV + bias audit
├── inspect_data.py             # Quick data inspection script
├── generate_cover.py           # Cover image generation
├── submission.csv              # Test set predictions (20,000 rows)
├── cover_image.png             # Competition cover image (560x280)
├── WRITEUP.md                  # Project writeup draft
└── .gitignore
```

> **Note:** Raw data files (`train.csv`, `test.csv`, `chief_complaints.csv`, `patient_history.csv`) are not included. Download them from the [competition data page](https://www.kaggle.com/competitions/triagegeist/data).

## Setup & Reproducibility

### Requirements

```bash
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn scipy jupyter
```

Or with conda:

```bash
conda create -n triagegeist python=3.12
conda activate triagegeist
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn scipy jupyter
```

### Running the Notebook

1. Download competition data files into the project root
2. Open `submission_notebook.ipynb` in Jupyter
3. Run all cells top to bottom — expected runtime ~5 minutes on CPU

### Running the Training Script

```bash
python train_model.py
```

Outputs: `submission.csv`, `oof_preds_lgbm.npy`, `test_preds_lgbm.npy`, `cv_metrics.json`

## Approach

- **Model:** LightGBM multiclass classifier with 5-fold stratified CV and early stopping
- **Features:** 79 tabular (vitals, demographics, engineered) + 150 TF-IDF text features from free-text chief complaints
- **Key engineering:** Missing vital sign indicators, urgency keyword flags, NEWS2 risk buckets, comorbidity burden aggregates
- **Evaluation:** Quadratic Weighted Kappa (primary), Macro F1, Accuracy
- **Bias audit:** Prediction error rates stratified by sex, age group, language, and insurance type

## Random Seed

All experiments use `random_state=42` for full reproducibility.
