"""
Triagegeist — Model Training Pipeline
Predicts triage_acuity (1–5 ordinal) using LightGBM + feature engineering.
Run: conda run -n rec_system python train_model.py
"""

import pandas as pd
import numpy as np
import re
import os
import json
import warnings
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             confusion_matrix, classification_report)
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import scipy.sparse as sp

warnings.filterwarnings("ignore")

DATA_DIR = Path(__file__).parent
SEED = 42
N_FOLDS = 5

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load & merge
# ─────────────────────────────────────────────────────────────────────────────
def load_and_merge():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")
    cc    = pd.read_csv(DATA_DIR / "chief_complaints.csv")
    hx    = pd.read_csv(DATA_DIR / "patient_history.csv")

    for df in [train, test]:
        df_id = df["patient_id"]
        cc_sub = cc[cc["patient_id"].isin(df_id)]
        hx_sub = hx[hx["patient_id"].isin(df_id)]
        df.drop(columns=["chief_complaint_system"], inplace=True, errors="ignore")
        df.update(df.merge(cc_sub, on="patient_id", how="left").set_index(df.index))
        df.update(df.merge(hx_sub, on="patient_id", how="left").set_index(df.index))

    train = train.merge(cc, on="patient_id", how="left")
    train = train.merge(hx, on="patient_id", how="left")
    test  = test.merge(cc,  on="patient_id", how="left")
    test  = test.merge(hx,  on="patient_id", how="left")
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Feature engineering
# ─────────────────────────────────────────────────────────────────────────────
HX_COLS = [f"hx_{c}" for c in [
    "hypertension","diabetes_type2","diabetes_type1","asthma","copd",
    "heart_failure","atrial_fibrillation","ckd","liver_disease","malignancy",
    "obesity","depression","anxiety","dementia","epilepsy","hypothyroidism",
    "hyperthyroidism","hiv","coagulopathy","immunosuppressed","pregnant",
    "substance_use_disorder","coronary_artery_disease","stroke_prior",
    "peripheral_vascular_disease"
]]

VITAL_COLS = ["systolic_bp","diastolic_bp","mean_arterial_pressure","pulse_pressure",
              "heart_rate","respiratory_rate","temperature_c","spo2",
              "gcs_total","pain_score","shock_index","news2_score"]

CAT_COLS = ["arrival_mode","arrival_day","arrival_season","shift","age_group","sex",
            "language","insurance_type","transport_origin","pain_location",
            "mental_status_triage","chief_complaint_system","site_id","triage_nurse_id"]

HIGH_URGENCY_KW = r"arrest|haemorrhage|hemorrhage|haematoma|hematoma|severe|" \
                  r"acute|critical|ruptured|rupture|septic|sepsis|stroke|infarct|" \
                  r"trauma|unconscious|resuscit|haemothorax|haemodynamic|" \
                  r"unstable|organ dysfunction|organ failure|respiratory failure|" \
                  r"cardiac|coma|status epilepticus|anaphylaxis|multi.trauma"
MED_URGENCY_KW  = r"moderate|worsening|increasing|significant|sudden|new onset|" \
                  r"progressing|deteriorat|worsened|aggravated|persistent"
LOW_URGENCY_KW  = r"\bmild\b|minor|intermittent|chronic|review|question|advice|" \
                  r"\bcheck\b|stable|routine|followup|follow.up|elective"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ── Missing indicators ───────────────────────────────────────────────
    df["miss_bp"]   = df["systolic_bp"].isna().astype(int)
    df["miss_rr"]   = df["respiratory_rate"].isna().astype(int)
    df["miss_temp"] = df["temperature_c"].isna().astype(int)

    # ── Fix negative pulse pressure ──────────────────────────────────────
    df["pulse_pressure"] = df["pulse_pressure"].abs()

    # ── Vital ratios & interactions ──────────────────────────────────────
    df["hr_map_ratio"] = df["heart_rate"] / (df["mean_arterial_pressure"] + 1e-3)
    df["rr_spo2_ratio"] = df["respiratory_rate"] / (df["spo2"] + 1e-3)
    df["temp_hr_product"] = df["temperature_c"] * df["heart_rate"]

    # NEWS2 bucket (0, 1-2, 3-4, 5-6, 7+) → ordinal integer
    def news2_bucket(x):
        if pd.isna(x): return np.nan
        if x == 0: return 0
        if x <= 2: return 1
        if x <= 4: return 2
        if x <= 6: return 3
        return 4
    df["news2_bucket"] = df["news2_score"].apply(news2_bucket)

    # ── Chief complaint text features ────────────────────────────────────
    cc = df["chief_complaint_raw"].fillna("").str.lower()
    df["cc_len"]          = cc.str.len()
    df["cc_word_count"]   = cc.str.split().str.len()
    df["cc_high_urgency"] = cc.str.contains(HIGH_URGENCY_KW, na=False).astype(int)
    df["cc_med_urgency"]  = cc.str.contains(MED_URGENCY_KW, na=False).astype(int)
    df["cc_low_urgency"]  = cc.str.contains(LOW_URGENCY_KW, na=False).astype(int)
    df["cc_urgency_score"] = df["cc_high_urgency"]*2 + df["cc_med_urgency"] - df["cc_low_urgency"]

    # ── Comorbidity burden ───────────────────────────────────────────────
    hx_present = [c for c in HX_COLS if c in df.columns]
    df["total_comorbidities"] = df[hx_present].sum(axis=1)
    df["has_cardiac_hx"]   = df[[c for c in hx_present if c in
                                  ["hx_heart_failure","hx_atrial_fibrillation",
                                   "hx_coronary_artery_disease"]]].any(axis=1).astype(int)
    df["has_respiratory_hx"] = df[[c for c in hx_present if c in
                                    ["hx_asthma","hx_copd"]]].any(axis=1).astype(int)
    df["has_neuro_hx"]     = df[[c for c in hx_present if c in
                                  ["hx_dementia","hx_epilepsy","hx_stroke_prior"]]].any(axis=1).astype(int)

    # ── Age × comorbidity interaction ────────────────────────────────────
    df["age_x_comorbidities"] = df["age"] * df["total_comorbidities"]

    # ── Time features ────────────────────────────────────────────────────
    df["is_night"] = (df["shift"] == "night").astype(int)
    df["is_weekend"] = df["arrival_day"].isin(["Saturday","Sunday"]).astype(int)

    return df


def encode_categoricals(train: pd.DataFrame, test: pd.DataFrame, cat_cols: list):
    """OrdinalEncoder fit on train, applied to both."""
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    existing = [c for c in cat_cols if c in train.columns]
    train = train.copy()
    test  = test.copy()
    train[existing] = enc.fit_transform(train[existing].astype(str))
    test[existing]  = enc.transform(test[existing].astype(str))
    return train, test, enc


def build_tfidf(train: pd.DataFrame, test: pd.DataFrame, max_features: int = 150):
    """TF-IDF on chief_complaint_raw — fit on train only."""
    tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=10,
        sublinear_tf=True,
        strip_accents="unicode"
    )
    train_tfidf = tfidf.fit_transform(train["chief_complaint_raw"].fillna("").str.lower())
    test_tfidf  = tfidf.transform(test["chief_complaint_raw"].fillna("").str.lower())
    feat_names  = [f"tfidf_{f}" for f in tfidf.get_feature_names_out()]
    return train_tfidf, test_tfidf, feat_names, tfidf


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Build feature matrix
# ─────────────────────────────────────────────────────────────────────────────
def build_features(train: pd.DataFrame, test: pd.DataFrame, use_tfidf: bool = True):
    # Engineer
    train = engineer_features(train)
    test  = engineer_features(test)

    # Encode categoricals
    train, test, enc = encode_categoricals(train, test, CAT_COLS)

    # Tabular features
    derived = ["miss_bp","miss_rr","miss_temp","hr_map_ratio","rr_spo2_ratio",
               "temp_hr_product","news2_bucket","cc_len","cc_word_count",
               "cc_high_urgency","cc_med_urgency","cc_low_urgency","cc_urgency_score",
               "total_comorbidities","has_cardiac_hx","has_respiratory_hx","has_neuro_hx",
               "age_x_comorbidities","is_night","is_weekend"]
    num_base = ["age","num_prior_ed_visits_12m","num_prior_admissions_12m",
                "num_active_medications","num_comorbidities","weight_kg","height_cm","bmi"]
    tab_cols = num_base + VITAL_COLS + CAT_COLS + derived
    hx_present = [c for c in HX_COLS if c in train.columns]
    tab_cols = [c for c in tab_cols if c in train.columns] + hx_present

    X_train_tab = train[tab_cols].values.astype(np.float32)
    X_test_tab  = test[tab_cols].values.astype(np.float32)

    if use_tfidf:
        X_train_tfidf, X_test_tfidf, tfidf_names, tfidf_model = build_tfidf(train, test)
        X_train = sp.hstack([X_train_tab, X_train_tfidf], format="csr")
        X_test  = sp.hstack([X_test_tab,  X_test_tfidf],  format="csr")
        all_cols = tab_cols + tfidf_names
    else:
        X_train = X_train_tab
        X_test  = X_test_tab
        all_cols = tab_cols

    y_train = train["triage_acuity"].values - 1   # 0-indexed for LightGBM
    return X_train, y_train, X_test, all_cols, test["patient_id"]


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Metrics
# ─────────────────────────────────────────────────────────────────────────────
def qwk(y_true, y_pred):
    """Quadratic Weighted Kappa — standard ordinal metric."""
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def evaluate(y_true, y_pred, label=""):
    acc   = accuracy_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro")
    kappa = qwk(y_true, y_pred)
    print(f"  {label:12s}  Acc={acc:.4f}  MacroF1={f1:.4f}  QWK={kappa:.4f}")
    return {"acc": acc, "f1": f1, "qwk": kappa}


# ─────────────────────────────────────────────────────────────────────────────
# 5.  LightGBM cross-validation
# ─────────────────────────────────────────────────────────────────────────────
LGBM_PARAMS = {
    "objective":        "multiclass",
    "num_class":        5,
    "metric":           "multi_logloss",
    "boosting_type":    "gbdt",
    "n_estimators":     1000,
    "learning_rate":    0.05,
    "num_leaves":       127,
    "max_depth":        -1,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     5,
    "reg_alpha":        0.1,
    "reg_lambda":       1.0,
    "n_jobs":           -1,
    "random_state":     SEED,
    "verbose":          -1,
}


def train_cv(X, y, X_test, n_folds=N_FOLDS):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    oof_preds  = np.zeros((len(y), 5))
    test_preds = np.zeros((X_test.shape[0], 5))
    fold_metrics = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        model = lgb.LGBMClassifier(**LGBM_PARAMS)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                lgb.log_evaluation(-1)
            ]
        )

        oof_preds[va_idx]  = model.predict_proba(X_va)
        test_preds        += model.predict_proba(X_test) / n_folds

        y_va_pred = oof_preds[va_idx].argmax(axis=1)
        m = evaluate(y_va, y_va_pred, label=f"Fold {fold}")
        fold_metrics.append(m)
        print(f"    best_iter={model.best_iteration_}")

    # OOF aggregate
    oof_labels = oof_preds.argmax(axis=1)
    print("\n── OOF Performance ──")
    oof_m = evaluate(y, oof_labels, label="OOF")
    print("\nClassification Report (0-indexed, add 1 for actual acuity):")
    print(classification_report(y, oof_labels,
                                  target_names=[f"Acuity {i+1}" for i in range(5)]))
    print("Confusion Matrix:")
    print(confusion_matrix(y, oof_labels))

    return oof_preds, test_preds, fold_metrics, oof_m


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Post-process: ordinal calibration
# ─────────────────────────────────────────────────────────────────────────────
def ordinal_predict(proba: np.ndarray) -> np.ndarray:
    """
    For ordinal targets: use argmax on raw probabilities (works well for LightGBM).
    Could also use cumulative logit calibration but argmax is typically best.
    """
    return proba.argmax(axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Bias / fairness analysis
# ─────────────────────────────────────────────────────────────────────────────
def bias_analysis(train_df, oof_preds, y_true):
    print("\n── Bias / Fairness Analysis ──")
    pred_labels = oof_preds.argmax(axis=1) + 1   # back to 1-indexed
    y_true_1idx = y_true + 1

    analysis_df = train_df[["sex","age_group","language","insurance_type"]].copy()
    analysis_df["true_acuity"] = y_true_1idx
    analysis_df["pred_acuity"] = pred_labels
    analysis_df["error"] = analysis_df["pred_acuity"] - analysis_df["true_acuity"]
    analysis_df["abs_error"] = analysis_df["error"].abs()
    analysis_df["undertriage"] = (analysis_df["error"] > 0).astype(int)  # predicted less urgent
    analysis_df["overtriage"]  = (analysis_df["error"] < 0).astype(int)

    for col in ["sex","age_group","language","insurance_type"]:
        print(f"\n  Bias by {col}:")
        grp = analysis_df.groupby(col).agg(
            n=("true_acuity","count"),
            mean_error=("error","mean"),
            undertriage_pct=("undertriage","mean"),
            overtriage_pct=("overtriage","mean"),
            mean_abs_error=("abs_error","mean"),
        ).round(3)
        print(grp.to_string())
    return analysis_df


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Save submission
# ─────────────────────────────────────────────────────────────────────────────
def save_submission(test_pids, test_preds, path="submission.csv"):
    labels = ordinal_predict(test_preds) + 1   # back to 1-indexed
    sub = pd.DataFrame({"patient_id": test_pids, "triage_acuity": labels})
    sub.to_csv(DATA_DIR / path, index=False)
    print(f"\nSaved: {path}  ({len(sub)} rows)")
    print(sub["triage_acuity"].value_counts().sort_index())
    return sub


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")
    train_raw, test_raw = load_and_merge()
    print(f"Train: {train_raw.shape}, Test: {test_raw.shape}")

    print("\nBuilding features (tabular + TF-IDF)...")
    X_train, y_train, X_test, feat_names, test_pids = build_features(
        train_raw, test_raw, use_tfidf=True
    )
    print(f"Feature matrix: train={X_train.shape}, test={X_test.shape}")
    print(f"  Tabular cols: {len([f for f in feat_names if not f.startswith('tfidf_')])}")
    print(f"  TF-IDF cols:  {len([f for f in feat_names if f.startswith('tfidf_')])}")

    print(f"\nTraining LightGBM with {N_FOLDS}-fold CV...")
    oof_preds, test_preds, fold_metrics, oof_m = train_cv(X_train, y_train, X_test)

    print("\n── Fold Summary ──")
    for i, m in enumerate(fold_metrics, 1):
        print(f"  Fold {i}: Acc={m['acc']:.4f}  F1={m['f1']:.4f}  QWK={m['qwk']:.4f}")
    print(f"  Mean:   Acc={np.mean([m['acc'] for m in fold_metrics]):.4f}  "
          f"F1={np.mean([m['f1'] for m in fold_metrics]):.4f}  "
          f"QWK={np.mean([m['qwk'] for m in fold_metrics]):.4f}")

    # Bias analysis (uses original train for demographic cols)
    # Need to re-engineer to get proper indices
    train_eng = engineer_features(train_raw)
    bias_df = bias_analysis(train_eng, oof_preds, y_train)

    # Save submission
    sub = save_submission(test_pids, test_preds)

    # Save OOF for ensemble
    np.save(DATA_DIR / "oof_preds_lgbm.npy", oof_preds)
    np.save(DATA_DIR / "test_preds_lgbm.npy", test_preds)

    # Save metrics
    metrics_out = {
        "oof": oof_m,
        "folds": fold_metrics,
        "mean_acc": float(np.mean([m["acc"] for m in fold_metrics])),
        "mean_f1":  float(np.mean([m["f1"]  for m in fold_metrics])),
        "mean_qwk": float(np.mean([m["qwk"] for m in fold_metrics])),
    }
    with open(DATA_DIR / "cv_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print("\nSaved: oof_preds_lgbm.npy, test_preds_lgbm.npy, cv_metrics.json")
    print("\nDone.")


if __name__ == "__main__":
    main()
