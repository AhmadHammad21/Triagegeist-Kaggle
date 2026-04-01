"""
Quick data inspection script for Triagegeist competition.
Reads only samples to keep it fast. Run this before the EDA notebook.
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def load_data(nrows=None):
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), nrows=nrows)
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), nrows=nrows)
    complaints = pd.read_csv(os.path.join(DATA_DIR, "chief_complaints.csv"), nrows=nrows)
    history = pd.read_csv(os.path.join(DATA_DIR, "patient_history.csv"), nrows=nrows)
    sample_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"), nrows=nrows)
    return train, test, complaints, history, sample_sub

def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def inspect_basic(df, name):
    section(f"{name} — Basic Info")
    print(f"Shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"\nDtypes:\n{df.dtypes.value_counts()}")
    print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")

def inspect_missing(df, name):
    section(f"{name} — Missing Values")
    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        print("No missing values.")
    else:
        miss_pct = (miss / len(df) * 100).round(2)
        print(pd.DataFrame({"count": miss, "pct": miss_pct}).to_string())

def inspect_target(train):
    section("Target: triage_acuity distribution")
    vc = train["triage_acuity"].value_counts().sort_index()
    pct = (vc / len(train) * 100).round(2)
    df = pd.DataFrame({"count": vc, "pct%": pct})
    print(df)
    print(f"\nLevel meanings: 1=Immediate, 2=Emergent, 3=Urgent, 4=Semi-urgent, 5=Non-urgent")
    print(f"Min: {train['triage_acuity'].min()}, Max: {train['triage_acuity'].max()}")

def inspect_numerics(train):
    section("Numeric Features — Summary Stats")
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    exclude = ["triage_acuity"]
    num_cols = [c for c in num_cols if c not in exclude]
    print(train[num_cols].describe().round(2).to_string())

def inspect_categoricals(train):
    section("Categorical Features — Value Counts")
    cat_cols = train.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ["patient_id"]]
    for col in cat_cols:
        vc = train[col].value_counts()
        print(f"\n{col} ({vc.nunique()} unique):")
        print(vc.head(10).to_string())

def inspect_correlations(train):
    section("Numeric Correlations with Target")
    num_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    corr = train[num_cols].corr()["triage_acuity"].drop("triage_acuity").sort_values(key=abs, ascending=False)
    print(corr.round(3).to_string())

def inspect_complaints(complaints):
    section("Chief Complaints — Sample & Stats")
    print(f"Shape: {complaints.shape}")
    print(f"\nchief_complaint_system distribution:")
    print(complaints["chief_complaint_system"].value_counts().to_string())
    print(f"\nSample raw complaints:")
    for txt in complaints["chief_complaint_raw"].sample(10, random_state=42):
        print(" ", txt.encode("ascii", errors="replace").decode("ascii"))
    print(f"\nAvg complaint length: {complaints['chief_complaint_raw'].str.len().mean():.1f} chars")

def inspect_history(history):
    section("Patient History — Comorbidity Prevalence")
    hx_cols = [c for c in history.columns if c.startswith("hx_")]
    prevalence = history[hx_cols].mean().sort_values(ascending=False)
    print((prevalence * 100).round(2).to_string())
    print(f"\nMean comorbidities per patient: {history[hx_cols].sum(axis=1).mean():.2f}")

def inspect_acuity_by_feature(train, complaints, history):
    section("Triage Acuity by Key Features")

    # Acuity by mental status
    print("\nMean acuity by mental_status_triage:")
    print(train.groupby("mental_status_triage")["triage_acuity"].mean().sort_values().round(2).to_string())

    # Acuity by arrival mode
    print("\nMean acuity by arrival_mode:")
    print(train.groupby("arrival_mode")["triage_acuity"].mean().sort_values().round(2).to_string())

    # Acuity by chief complaint system
    print("\nMean acuity by chief_complaint_system:")
    print(train.groupby("chief_complaint_system")["triage_acuity"].mean().sort_values().round(2).to_string())

    # Acuity by age group
    print("\nMean acuity by age_group:")
    print(train.groupby("age_group")["triage_acuity"].mean().sort_values().round(2).to_string())

    # Acuity by NEWS2 score buckets
    if "news2_score" in train.columns:
        bins = pd.cut(train["news2_score"], bins=[-1, 0, 2, 5, 7, 100])
        print("\nMean acuity by NEWS2 score bucket:")
        print(train.groupby(bins)["triage_acuity"].mean().round(2).to_string())

def check_id_overlap(train, test, complaints, history):
    section("Patient ID Overlaps")
    train_ids = set(train["patient_id"])
    test_ids = set(test["patient_id"])
    complaint_ids = set(complaints["patient_id"])
    history_ids = set(history["patient_id"])

    print(f"Train IDs: {len(train_ids)}")
    print(f"Test IDs:  {len(test_ids)}")
    print(f"Train & Test overlap: {len(train_ids & test_ids)}")
    print(f"Complaint coverage of train: {len(train_ids & complaint_ids)} / {len(train_ids)}")
    print(f"Complaint coverage of test:  {len(test_ids & complaint_ids)} / {len(test_ids)}")
    print(f"History coverage of train: {len(train_ids & history_ids)} / {len(train_ids)}")
    print(f"History coverage of test:  {len(test_ids & history_ids)} / {len(test_ids)}")

def main():
    print("Loading full datasets...")
    train, test, complaints, history, sample_sub = load_data()

    inspect_basic(train, "train.csv")
    inspect_basic(test, "test.csv")
    inspect_basic(complaints, "chief_complaints.csv")
    inspect_basic(history, "patient_history.csv")

    inspect_missing(train, "train.csv")
    inspect_missing(test, "test.csv")
    inspect_missing(complaints, "chief_complaints.csv")
    inspect_missing(history, "patient_history.csv")

    inspect_target(train)
    inspect_numerics(train)
    inspect_categoricals(train)
    inspect_correlations(train)
    inspect_complaints(complaints)
    inspect_history(history)
    inspect_acuity_by_feature(train, complaints, history)
    check_id_overlap(train, test, complaints, history)

    section("Sample Submission")
    print(sample_sub.head(5).to_string())
    print(f"\nPrediction is triage_acuity (1-5 ordinal classification)")

if __name__ == "__main__":
    main()
