"""
Hyperparameter tuning for Random Forest using GridSearchCV.

Random Forest is used here because it is the most commonly tuned baseline
tree-ensemble and exposes interpretable feature importances. The script
demonstrates a complete tuning workflow (search space, cross-validation,
refit) regardless of the underlying signal strength of the dataset.
"""
import warnings
warnings.filterwarnings("ignore")

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_and_prepare, NUMERIC_FEATURES, CATEGORICAL_FEATURES

RANDOM_STATE = 42


def main():
    X, y, _ = load_and_prepare()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_grid = {
        "model__n_estimators": [100, 300, 500],
        "model__max_depth": [4, 8, 12, None],
        "model__min_samples_leaf": [1, 5, 10],
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=skf, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)

    print("Best params:", search.best_params_)
    print("Best CV ROC-AUC:", search.best_score_)

    test_auc = search.score(X_test, y_test)
    print("Test ROC-AUC with tuned model:", test_auc)

    joblib.dump(search.best_estimator_, "models/tuned_random_forest.joblib")

    summary = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").head(10)
    summary.to_csv("outputs/hyperparameter_tuning_results.csv", index=False)
    print("\nTop 10 parameter combinations saved to outputs/hyperparameter_tuning_results.csv")


if __name__ == "__main__":
    main()
