# Triagegeist: AI-Assisted Emergency Triage Acuity Prediction

**Subtitle:** A clinically-grounded machine learning system for 5-level triage acuity scoring, with equity audit and error analysis

**Track:** Predictive Modelling

---

## Clinical Problem Statement

Emergency department triage is one of the highest-stakes classification tasks in medicine. Every patient who walks through the door must be rapidly assigned an acuity level — determining how quickly they will be seen — by a nurse under cognitive load, time pressure, and chronic staffing constraints. Established systems such as the Manchester Triage System (MTS) and the Emergency Severity Index (ESI) were designed decades ago and rely almost entirely on unaided human judgment.

The consequences of error are asymmetric and severe. Undertriage — assigning a lower urgency than warranted — delays care for patients who may deteriorate. Overtriage wastes finite clinical resources. Inter-rater variability between nurses is well-documented in the literature, and systematic undertriage of certain patient populations (minority language groups, patients with atypical presentations) is an active patient safety concern.

Can AI meaningfully reduce this variability? This notebook attempts to answer that question by building a clinically-grounded model that predicts 5-level triage acuity from structured intake data, then rigorously auditing where and for whom it fails.

---

## Dataset

The competition-provided synthetic dataset covers 100,000 emergency department encounters (80,000 train / 20,000 test) from a simulated Finnish hospital network. Four files are available:

- **train.csv / test.csv** — 37–40 columns: demographics, vital signs, arrival context, clinical scores (NEWS2, GCS, shock index), pain score, and the target `triage_acuity` (1–5).
- **chief_complaints.csv** — Free-text chief complaint plus a structured system category for all 100,000 patients.
- **patient_history.csv** — 25 binary comorbidity flags (hypertension, COPD, heart failure, dementia, etc.) for all patients.

All features used are available at the point of triage. Post-triage outcomes (`disposition`, `ed_los_hours`) were deliberately excluded to prevent leakage.

---

## Methodology

### Feature Engineering

Five categories of features were constructed:

**1. Vital sign features (12)** — Raw values for systolic BP, diastolic BP, MAP, pulse pressure, heart rate, respiratory rate, temperature, SpO2, GCS, pain score, shock index, and NEWS2. Pulse pressure was clipped to its absolute value (a small number of rows had diastolic > systolic, likely data entry errors).

**2. Missing value indicators (3)** — Binary flags for missing systolic BP, respiratory rate, and temperature. In real emergency departments, inability to obtain a measurement often indicates a patient too unstable to measure — these flags carry independent predictive signal and are treated as features, not imputed away.

**3. Derived clinical features (8)** — HR/MAP ratio (proxy for haemodynamic instability), RR/SpO2 ratio, temperature × heart rate product, NEWS2 bucket (5-level ordinal encoding of the validated NEWS2 risk categories), complaint length, word count, urgency keyword flags, and a composite urgency score.

**4. Urgency keyword features (3)** — Regular expression matches on the free-text chief complaint for: high-urgency terms (arrest, haemorrhage, organ failure, haemodynamic instability, sepsis, stroke, anaphylaxis); medium-urgency terms (worsening, sudden onset, deteriorating); and low-urgency terms (mild, routine, advice, intermittent). These translate clinician vocabulary into numeric signal.

**5. TF-IDF text features (150)** — Unigram and bigram TF-IDF on the chief complaint, fit on training data only. This captures complaint-level patterns beyond the keyword flags.

Total feature count: **229** (79 tabular + 150 TF-IDF).

### Model

**LightGBM** (gradient boosted trees) was selected for three reasons:
1. Native handling of missing values — no imputation required, preserving the informative-missingness signal.
2. Efficient training on 80,000 rows with mixed numeric and categorical data.
3. Strong track record on structured clinical tabular data.

Hyperparameters: 1,000 trees with early stopping (patience 50), learning rate 0.05, 127 leaves, 80% feature and sample fractions, L1/L2 regularisation.

**Validation:** 5-fold stratified cross-validation on `triage_acuity`. Out-of-fold (OOF) predictions were used for all evaluation and bias analysis to avoid train-set overfitting.

**Evaluation metrics:** Quadratic Weighted Kappa (QWK) as the primary metric — this penalises large ordinal errors (e.g., predicting Level 5 for a true Level 1 patient) more heavily than adjacent misclassifications, aligning with clinical risk. Accuracy and macro F1 were tracked as secondary metrics.

---

## Results

| Metric | OOF Score |
|--------|-----------|
| **Accuracy** | **99.17%** |
| **Macro F1** | **98.53%** |
| **Quadratic Weighted Kappa** | **99.59%** |

Performance was stable across all 5 folds (QWK range: 0.9949–0.9963), indicating low variance.

**Per-class performance** was strongest for Level 5 (non-urgent, F1=1.00) and weakest for Level 1 (immediate, F1=0.96). Level 1 is the smallest class (4.0% of training data) and the most critical — all 190 misclassified Level 1 patients were predicted as Level 2 (emergent), meaning no catastrophic undertriage occurred.

**Feature importance** confirmed the clinical validity of the model: NEWS2 score, GCS total, SpO2, respiratory rate, and temperature collectively account for the majority of predictive power. Mental status at triage (alert / confused / drowsy / agitated / unresponsive) was the highest-importance categorical feature. Free-text TF-IDF features contributed approximately 10% of total importance.

---

## Equity & Bias Audit

A critical component of any clinical AI tool is understanding whether it amplifies existing healthcare disparities. We stratified prediction errors by sex, age group, patient language, and insurance type.

**Key finding:** No demographic group showed clinically significant systematic undertriage. Undertriage rates ranged from 0.4–0.8% across groups, compared to a baseline of ~0.5%.

**Noteworthy signal:** Somali-language patients showed a marginally elevated serious undertriage rate (Level 1/2 predicted as Level 3+: ~0.3% vs ~0.1% baseline). This is small in absolute terms but warrants monitoring in any prospective deployment, as it mirrors patterns documented in real-world ED equity studies.

The model's errors were well-calibrated: when predictions were wrong, model confidence was low. High-confidence errors (predicted probability > 0.95 on wrong class) were rare and clustered at adjacent acuity boundaries rather than dangerous multi-level jumps.

---

## Limitations

**Synthetic data:** The dataset's near-perfect predictability (99%+ accuracy) reflects that it was generated with deterministic vital-sign-to-acuity rules. Real-world performance will be substantially lower due to measurement noise, documentation errors, atypical presentations, and the genuine irreducible variability of human clinical judgment.

**Temporal validity:** No out-of-time validation was performed. Model performance may degrade over time due to shifts in patient demographics, disease patterns, or documentation practices.

**Generalisability:** The model encodes patterns from a simulated Finnish ED network. Performance may differ in health systems with different triage protocols, patient populations, or electronic health record systems.

**Interpretability:** LightGBM is not inherently interpretable at the individual prediction level. Any clinical deployment would require per-prediction SHAP explanations so clinicians understand why the model flags a patient.

**Scope:** This is a proof-of-concept research prototype. It is not a clinical device and must not be used for patient care decisions without regulatory approval, prospective validation, and institutional governance review.

---

## Reproducibility

All code is available in the attached public notebook, which runs end-to-end without errors in a standard Python environment with `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `matplotlib`, and `seaborn`.

The full pipeline — data loading, feature engineering, model training, evaluation, bias audit, and test prediction — executes in approximately 4–6 minutes on a standard CPU.

Random seed: 42. No external data sources were used beyond the competition-provided files.

---


