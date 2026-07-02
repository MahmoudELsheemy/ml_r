"""
Data loading, cleaning, and feature engineering for the Heart Disease dataset.
"""
import pandas as pd
import numpy as np


RAW_PATH = "data/heart_disease_data.xlsx"

NUMERIC_FEATURES = [
    "Age", "BMI", "Heart_Rate", "Cholesterol_Level",
    "Systolic_BP", "Diastolic_BP", "Pulse_Pressure", "Days_Since_Visit",
]
CATEGORICAL_FEATURES = [
    "Gender", "City", "Diabetic", "Smoker", "Medications",
    "Follow_Up", "Diagnosis_Code", "Notes",
]
TARGET = "Heart_Disease"


def load_raw_data(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw Excel dataset."""
    df = pd.read_excel(path)
    return df


def engineer_features(df: pd.DataFrame, reference_date: str = "2026-06-28") -> pd.DataFrame:
    """Clean the raw dataframe and engineer model-ready features.

    - Drops identifier / free-text columns that carry no predictive signal
      (Column1 ID, patient Name) to avoid leakage and overfitting on noise.
    - Splits Blood_Pressure ("120/80") into Systolic_BP / Diastolic_BP and
      derives Pulse_Pressure.
    - Converts Last_Visit_Date into a numeric "days since visit" feature
      relative to a fixed reference date, which is far more useful to a
      model than a raw date string.
    """
    df = df.copy()

    # --- Blood pressure split ---
    bp_split = df["Blood_Pressure"].str.split("/", expand=True)
    df["Systolic_BP"] = pd.to_numeric(bp_split[0], errors="coerce")
    df["Diastolic_BP"] = pd.to_numeric(bp_split[1], errors="coerce")
    df["Pulse_Pressure"] = df["Systolic_BP"] - df["Diastolic_BP"]

    # --- Date -> numeric recency feature ---
    df["Last_Visit_Date"] = pd.to_datetime(df["Last_Visit_Date"], errors="coerce")
    ref = pd.Timestamp(reference_date)
    df["Days_Since_Visit"] = (ref - df["Last_Visit_Date"]).dt.days

    # --- Drop non-predictive identifier / free-text columns ---
    df = df.drop(columns=["Column1", "Name", "Blood_Pressure", "Last_Visit_Date"])

    return df


def get_feature_target_split(df: pd.DataFrame):
    """Return X (features) and y (target) after engineering."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET]
    return X, y


def load_and_prepare(path: str = RAW_PATH, reference_date: str = "2026-06-28"):
    """Convenience function: load raw file, engineer features, split X/y."""
    raw = load_raw_data(path)
    engineered = engineer_features(raw, reference_date=reference_date)
    X, y = get_feature_target_split(engineered)
    return X, y, engineered


if __name__ == "__main__":
    X, y, full = load_and_prepare()
    print("Feature matrix shape:", X.shape)
    print("Target distribution:\n", y.value_counts(normalize=True))
    print(X.head())
