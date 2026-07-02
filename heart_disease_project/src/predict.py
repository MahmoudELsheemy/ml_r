"""
Run inference with the trained best model on new patient records.

Usage:
    python src/predict.py --input path/to/new_patients.xlsx --output outputs/predictions.csv

The input file must have the same raw columns as the original dataset
(minus the target Heart_Disease, which is optional and ignored if present):
    Column1, Name, Age, Gender, City, BMI, Blood_Pressure, Heart_Rate,
    Cholesterol_Level, Diabetic, Smoker, Medications, Last_Visit_Date,
    Follow_Up, Diagnosis_Code, Notes
"""
import argparse
import joblib
import pandas as pd

from preprocessing import engineer_features, get_feature_target_split


def predict(input_path: str, output_path: str, model_path: str = "models/best_model.joblib"):
    pipeline = joblib.load(model_path)

    raw = pd.read_excel(input_path) if input_path.endswith((".xlsx", ".xls")) else pd.read_csv(input_path)
    engineered = engineer_features(raw)

    feature_cols = [c for c in engineered.columns if c != "Heart_Disease"]
    X_new = engineered[feature_cols]

    proba = pipeline.predict_proba(X_new)[:, 1]
    pred = pipeline.predict(X_new)

    result = raw.copy()
    result["Predicted_Heart_Disease"] = pred
    result["Heart_Disease_Probability"] = proba.round(4)
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} predictions to {output_path}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to new patient data (.xlsx or .csv)")
    parser.add_argument("--output", default="outputs/predictions.csv")
    parser.add_argument("--model", default="models/best_model.joblib")
    args = parser.parse_args()
    predict(args.input, args.output, args.model)
