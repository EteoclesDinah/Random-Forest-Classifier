from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
DATASET_DIR = BASE_DIR / "dataset"

RANDOM_STATE = 42


def load_dataset():
    """Load the built-in breast cancer dataset as a pandas DataFrame."""
    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.copy()
    df["target_name"] = df["target"].map(dict(enumerate(dataset.target_names)))
    return df, dataset.feature_names


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    DATASET_DIR.mkdir(exist_ok=True)

    df, feature_names = load_dataset()
    df = df.dropna()

    dataset_path = DATASET_DIR / "breast_cancer.csv"
    df.to_csv(dataset_path, index=False)

    X = df[list(feature_names)]
    y = df["target_name"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    random_forest = RandomForestClassifier(
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=1,
    )

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 15],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        estimator=random_forest,
        param_grid=param_grid,
        scoring="f1_weighted",
        cv=cv,
        n_jobs=1,
        return_train_score=True,
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("Dataset: Breast Cancer Wisconsin Diagnostic")
    print("Saved dataset:", dataset_path)
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best Cross-Validation F1 Score: {grid_search.best_score_:.4f}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=best_model.classes_))

    cv_results = pd.DataFrame(grid_search.cv_results_)
    cv_results = cv_results[
        [
            "param_n_estimators",
            "param_max_depth",
            "param_min_samples_split",
            "param_min_samples_leaf",
            "mean_test_score",
            "std_test_score",
            "rank_test_score",
        ]
    ].sort_values("rank_test_score")
    cv_results_path = REPORTS_DIR / "random_forest_cv_results.csv"
    cv_results.to_csv(cv_results_path, index=False)

    report_path = REPORTS_DIR / "random_forest_classification_report.txt"
    with report_path.open("w", encoding="utf-8") as file:
        file.write("Random Forest Classifier\n")
        file.write("Dataset: Breast Cancer Wisconsin Diagnostic\n\n")
        file.write(f"Best Parameters: {grid_search.best_params_}\n")
        file.write(f"Best Cross-Validation F1 Score: {grid_search.best_score_:.4f}\n\n")
        file.write(f"Accuracy : {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall   : {recall:.4f}\n")
        file.write(f"F1 Score : {f1:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(classification_report(y_test, y_pred, zero_division=0))
        file.write("\nConfusion Matrix:\n")
        file.write(str(confusion_matrix(y_test, y_pred, labels=best_model.classes_)))

    feature_importance = pd.DataFrame(
        {
            "Feature": X.columns,
            "Importance": best_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False)
    feature_importance_path = REPORTS_DIR / "random_forest_feature_importance.csv"
    feature_importance.to_csv(feature_importance_path, index=False)

    top_features = feature_importance.head(10).sort_values("Importance")
    plt.figure(figsize=(10, 6))
    plt.barh(top_features["Feature"], top_features["Importance"], color="#2f7f6f")
    plt.xlabel("Importance Score")
    plt.title("Top 10 Random Forest Feature Importances")
    plt.tight_layout()
    feature_plot_path = MODELS_DIR / "random_forest_feature_importance.png"
    plt.savefig(feature_plot_path, dpi=300)
    plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=best_model.classes_,
        cmap="Blues",
    )
    plt.title("Random Forest Confusion Matrix")
    plt.tight_layout()
    confusion_matrix_path = MODELS_DIR / "random_forest_confusion_matrix.png"
    plt.savefig(confusion_matrix_path, dpi=300)
    plt.close()

    model_path = MODELS_DIR / "best_random_forest_model.pkl"
    joblib.dump(best_model, model_path)

    print("\nSaved best model:", model_path)
    print("Saved classification report:", report_path)
    print("Saved cross-validation results:", cv_results_path)
    print("Saved feature importance CSV:", feature_importance_path)
    print("Saved feature importance plot:", feature_plot_path)
    print("Saved confusion matrix plot:", confusion_matrix_path)


if __name__ == "__main__":
    main()
