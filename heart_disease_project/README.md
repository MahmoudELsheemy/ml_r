# Heart Disease Prediction — Machine Learning Project

A complete, end-to-end ML pipeline built on `Version1__Cleaned___2_.xlsx`: data
cleaning and feature engineering, exploratory data analysis, training and
comparing 9 classification algorithms, hyperparameter tuning, and a
ready-to-use inference script.

```
heart_disease_project/
├── data/
│   └── heart_disease_data.xlsx        # original dataset (copied in)
├── src/
│   ├── preprocessing.py               # cleaning + feature engineering
│   ├── eda.py                         # exploratory data analysis & plots
│   ├── train_models.py                # trains & compares 9 models
│   ├── hyperparameter_tuning.py       # GridSearchCV on Random Forest
│   └── predict.py                     # inference on new patient data
├── models/
│   ├── best_model.joblib              # best pipeline (preprocessing + model)
│   ├── all_models.joblib              # every fitted pipeline, for comparison
│   ├── tuned_random_forest.joblib      # GridSearchCV-tuned Random Forest
│   └── best_model_info.json
├── outputs/
│   ├── figures/                       # all PNG charts (see below)
│   ├── model_comparison.csv           # full metrics table
│   ├── hyperparameter_tuning_results.csv
│   └── classification_report_best_model.txt
├── main.py                            # runs the full pipeline end-to-end
└── requirements.txt
```

## How to run it

```bash
pip install -r requirements.txt
python main.py            # EDA + train & compare all models
python main.py --tune     # also runs Random Forest hyperparameter search (~4 min)

# Score new patients (same raw columns as the original file, minus the target):
python src/predict.py --input new_patients.xlsx --output outputs/predictions.csv
```

## Dataset

10,000 patient records, 17 columns, target = `Heart_Disease` (binary: 1 =
diagnosed, 0 = not). Base rate is **24.6% positive**, no missing values.

**Feature engineering applied:**
- `Blood_Pressure` ("120/80") → split into `Systolic_BP`, `Diastolic_BP`, plus
  a derived `Pulse_Pressure`.
- `Last_Visit_Date` → converted to `Days_Since_Visit` (numeric recency).
- Dropped `Column1` (ID) and `Name` — pure identifiers, no predictive value,
  and `Name` is personally identifiable.
- Remaining categoricals (`Gender`, `City`, `Diabetic`, `Smoker`,
  `Medications`, `Follow_Up`, `Diagnosis_Code`, `Notes`) one-hot encoded;
  numeric features standardized.

## Models trained

Logistic Regression, K-Nearest Neighbors, Naive Bayes, Decision Tree, Random
Forest, Gradient Boosting, XGBoost, SVM (RBF), and a Neural Network (MLP) —
each as a full scikit-learn `Pipeline` (preprocessing + model) so they can be
saved, loaded, and applied to raw data in one step. Class imbalance
(~75/25) is handled with `class_weight="balanced"` (or `scale_pos_weight`
for XGBoost). Evaluated with a stratified 80/20 train/test split plus
5-fold stratified cross-validation.

## ⚠️ Key finding: this dataset shows no learnable signal for this target

This is the most important result of the project, and it would be
misleading to present the numbers below without it.

| Model | Test Accuracy | Precision | Recall | F1 | **ROC-AUC** |
|---|---|---|---|---|---|
| Neural Network (MLP) | 68.7% | 0.252 | 0.138 | 0.178 | **0.513** |
| SVM (RBF) | 52.6% | 0.243 | 0.439 | 0.313 | 0.502 |
| Decision Tree | 47.6% | 0.241 | 0.528 | 0.331 | 0.499 |
| Random Forest | 60.3% | 0.235 | 0.272 | 0.252 | 0.492 |
| Naive Bayes | 74.7% | 0.174 | 0.008 | 0.016 | 0.491 |
| Logistic Regression | 50.6% | 0.233 | 0.439 | 0.304 | 0.488 |
| Gradient Boosting | 75.5% | 1.000 | 0.004 | 0.008 | 0.481 |
| K-Nearest Neighbors | 74.3% | 0.220 | 0.018 | 0.034 | 0.479 |
| XGBoost | 53.4% | 0.228 | 0.376 | 0.284 | 0.479 |

**ROC-AUC of ~0.48–0.51 across every algorithm — including a tuned Random
Forest after a 36-combination grid search (best CV AUC 0.517) — means every
model performs at the level of a coin flip.** An AUC of 0.50 is what you get
by ranking patients at random; nothing here beats that in a way that would
hold up out of sample. The ~75% "accuracy" some models show is simply the
base rate of the majority class (no Heart Disease), not real predictive
skill — you can see this in the matching near-zero recall.

The EDA explains why (see `outputs/figures/03_correlation_heatmap.png` and
`04_categorical_rates.png`): every numeric feature correlates with the
target at **|r| ≤ 0.02**, and the heart-disease rate is essentially
constant (23–26%) across every category of every categorical feature
(Gender, City, Smoker, Diabetic, Medications, Diagnosis Code, etc). Several
numeric columns (BMI, Heart Rate, Blood Pressure, Cholesterol) also cluster
heavily around a few repeated placeholder-like values, which is consistent
with this being a synthetically generated dataset where the target was
assigned independently of the recorded features rather than real clinical
data with a genuine underlying relationship.

**What this means in practice:** the pipeline, code, and methodology are
all sound and reusable — but no model can be trusted to make real
predictions from this particular file. If the goal is a genuinely useful
heart-disease risk model, the path forward is better data, not better
algorithms. Concretely:
- Use a dataset with clinically meaningful variation in BP, cholesterol,
  heart rate, BMI, etc. (e.g. UCI Heart Disease, or real EHR extracts)
  rather than data clustered around constant placeholder values.
- If labels were simulated/assigned, regenerate them with an actual
  dependency on the input features (even a synthetic logistic rule) so a
  model has something real to learn.
- Re-run this exact pipeline (`python main.py --tune`) on the better data —
  every script here will work unchanged.

## What's in `outputs/figures/`

| File | Contents |
|---|---|
| `01_target_distribution.png` | Class balance (75% / 25%) |
| `02_numeric_distributions.png` | Histograms of each numeric feature by class |
| `03_correlation_heatmap.png` | Numeric feature correlations (all ≈ 0 with target) |
| `04_categorical_rates.png` | Heart-disease rate per category — flat everywhere |
| `05_roc_curves.png` | ROC curves for all 9 models vs. the random baseline |
| `06_confusion_matrix_best_model.png` | Confusion matrix for the best model |
| `07_feature_importance.png` | Random Forest feature importances (reflects noise, not signal) |
| `08_model_comparison_bar.png` | Accuracy/Precision/Recall/F1/AUC, all models |

## Using the saved model

```python
import joblib
pipeline = joblib.load("models/best_model.joblib")  # full preprocessing + model
pipeline.predict(X_new)
pipeline.predict_proba(X_new)
```

Or just run `python src/predict.py --input new_patients.xlsx` to score a new
batch of raw patient rows directly from an Excel/CSV file.
