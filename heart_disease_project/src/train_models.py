"""
Train and compare multiple classification models on the Heart Disease dataset.

Models compared:
    - Logistic Regression
    - K-Nearest Neighbors
    - Naive Bayes
    - Decision Tree
    - Random Forest
    - Gradient Boosting (sklearn)
    - XGBoost
    - Support Vector Machine
    - Multi-Layer Perceptron (Neural Network)

Outputs:
    - outputs/model_comparison.csv      : metrics table for all models
    - outputs/figures/05_roc_curves.png : ROC curves for all models
    - outputs/figures/06_confusion_*.png: confusion matrix for the best model
    - outputs/figures/07_feature_importance.png
    - models/best_model.joblib          : best pipeline (preprocessing + model)
    - models/all_models.joblib          : dict of all fitted pipelines
"""
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, ConfusionMatrixDisplay, classification_report
)
from xgboost import XGBClassifier

from preprocessing import load_and_prepare, NUMERIC_FEATURES, CATEGORICAL_FEATURES

RANDOM_STATE = 42
FIG_DIR = "outputs/figures"
MODEL_DIR = "models"


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def get_models(scale_pos_weight=1.0):
    """Return model dict. Class imbalance (~75/25) is handled via
    class_weight='balanced' (or scale_pos_weight for XGBoost) so that models
    are not simply rewarded for predicting the majority class."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1, scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
        ),
        "SVM (RBF)": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(32, 16), max_iter=500, random_state=RANDOM_STATE
        ),
    }


def evaluate_model(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }, y_pred, y_proba


def plot_roc_curves(results_proba, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, y_proba in results_proba.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random baseline (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - All Models")
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/05_roc_curves.png", dpi=150)
    plt.close()


def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Disease", "Disease"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/06_confusion_matrix_best_model.png", dpi=150)
    plt.close()


def plot_model_comparison_bar(results_df):
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    results_df.set_index("Model")[metrics].plot.bar(ax=ax)
    ax.set_title("Model Comparison Across Metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=8)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/08_model_comparison_bar.png", dpi=150)
    plt.close()


def plot_feature_importance(pipeline, model_name):
    try:
        model = pipeline.named_steps["model"]
        if not hasattr(model, "feature_importances_"):
            return
        ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
        cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
        feature_names = NUMERIC_FEATURES + cat_names
        importances = model.feature_importances_
        imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
        imp_df = imp_df.sort_values("importance", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#4C72B0")
        ax.set_title(f"Top 15 Feature Importances - {model_name}")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(f"{FIG_DIR}/07_feature_importance.png", dpi=150)
        plt.close()
    except Exception as e:
        print("Could not plot feature importance:", e)


def main():
    X, y, _ = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = build_preprocessor()
    spw = (y_train == 0).sum() / (y_train == 1).sum()
    models = get_models(scale_pos_weight=spw)

    all_results = []
    fitted_pipelines = {}
    roc_proba_store = {}
    cv_scores_summary = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        metrics, y_pred, y_proba = evaluate_model(name, pipe, X_test, y_test)
        all_results.append(metrics)
        roc_proba_store[name] = y_proba

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=-1)
        cv_scores_summary.append({
            "Model": name, "CV_ROC_AUC_mean": cv_auc.mean(), "CV_ROC_AUC_std": cv_auc.std()
        })
        print(f"Trained: {name:25s} | Test ROC-AUC: {metrics['ROC-AUC']:.4f} | "
              f"CV ROC-AUC: {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

    results_df = pd.DataFrame(all_results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    cv_df = pd.DataFrame(cv_scores_summary)
    merged = results_df.merge(cv_df, on="Model")
    merged.to_csv("outputs/model_comparison.csv", index=False)
    print("\n=== Final Model Comparison (sorted by Test ROC-AUC) ===")
    print(merged.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_model_name]
    print(f"\nBest model: {best_model_name}")

    # --- Save artifacts ---
    joblib.dump(best_pipeline, f"{MODEL_DIR}/best_model.joblib")
    joblib.dump(fitted_pipelines, f"{MODEL_DIR}/all_models.joblib")
    with open(f"{MODEL_DIR}/best_model_info.json", "w") as f:
        json.dump({
            "best_model_name": best_model_name,
            "metrics": results_df.iloc[0].to_dict()
        }, f, indent=2)

    # --- Plots ---
    plot_roc_curves(roc_proba_store, y_test)
    _, best_y_pred, _ = evaluate_model(best_model_name, best_pipeline, X_test, y_test)
    plot_confusion_matrix(y_test, best_y_pred, best_model_name)
    plot_model_comparison_bar(results_df)

    # Feature importance from Random Forest (or best tree model if available)
    tree_candidates = ["Random Forest", "XGBoost", "Gradient Boosting", "Decision Tree"]
    importance_source = best_model_name if best_model_name in tree_candidates else None
    if importance_source is None:
        for cand in tree_candidates:
            if cand in fitted_pipelines:
                importance_source = cand
                break
    if importance_source:
        plot_feature_importance(fitted_pipelines[importance_source], importance_source)

    # Classification report text file
    with open("outputs/classification_report_best_model.txt", "w") as f:
        f.write(f"Best Model: {best_model_name}\n\n")
        f.write(classification_report(y_test, best_y_pred, target_names=["No Disease", "Disease"]))

    print("\nAll outputs saved to outputs/ and models/")


if __name__ == "__main__":
    main()
