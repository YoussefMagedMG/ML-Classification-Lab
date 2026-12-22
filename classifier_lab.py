"""ML Classification Lab.

Choose one of ten classification datasets from a numbered menu, then compare
Logistic Regression and Gaussian Naive Bayes using the same train/test split.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    name: str
    file_name: str
    target: str
    drop_columns: tuple[str, ...] = ()
    description: str = ""


DATASETS: tuple[DatasetConfig, ...] = (
    DatasetConfig("student", "Student Classification", "student_classification_dataset_500.csv", "Final_Result", ("Student_ID",), "Predict whether a student passes or fails."),
    DatasetConfig("bank", "Bank Marketing", "bank.csv", "deposit", (), "Predict whether a client subscribes to a term deposit."),
    DatasetConfig("banknote", "Banknote Authentication", "banknote_authentication.csv", "class", (), "Classify banknotes from image-derived measurements."),
    DatasetConfig("cancer", "Breast Cancer", "cancer_data.csv", "diagnosis", ("id", "Unnamed: 32"), "Classify tumors as malignant or benign."),
    DatasetConfig("diabetes", "Diabetes", "diabetes.csv", "Outcome", (), "Predict diabetes outcome from health measurements."),
    DatasetConfig("glass", "Glass Identification", "glass_identification.csv", "Type_of_glass", (), "Identify glass type from chemical composition."),
    DatasetConfig("online_shopper", "Online Shopper Behavior", "online_shopper_behavior.csv", "Status", (), "Predict whether an online visitor becomes a buyer."),
    DatasetConfig("raisin", "Raisin", "raisin.csv", "Class", (), "Classify raisin variety from shape measurements."),
    DatasetConfig("seeds", "Seeds", "seeds.csv", "Class", (), "Classify wheat seed variety from kernel measurements."),
    DatasetConfig("wine", "Wine", "wine.csv", "class", (), "Classify wine cultivar from chemical analysis."),
)


def get_dataset(key_or_number: str | int) -> DatasetConfig:
    """Return a dataset by menu number or key."""
    if isinstance(key_or_number, int) or str(key_or_number).isdigit():
        index = int(key_or_number) - 1
        if 0 <= index < len(DATASETS):
            return DATASETS[index]
    for config in DATASETS:
        if config.key == str(key_or_number).lower():
            return config
    choices = ", ".join(config.key for config in DATASETS)
    raise ValueError(f"Unknown dataset '{key_or_number}'. Choose a number 1-{len(DATASETS)} or one of: {choices}")


def load_dataset(config: DatasetConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Load features and target, removing identifiers and empty columns."""
    df = pd.read_csv(DATA_DIR / config.file_name)
    df = df.drop(columns=[c for c in config.drop_columns if c in df.columns])
    df = df.dropna(axis=1, how="all")
    if config.target not in df.columns:
        raise ValueError(f"Target column '{config.target}' was not found in {config.file_name}")
    y = df[config.target]
    X = df.drop(columns=[config.target])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Impute numeric data; impute and one-hot encode categories."""
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
    transformers = []
    if numeric_features:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric_features))
    if categorical_features:
        transformers.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))]), categorical_features))
    return ColumnTransformer(transformers, sparse_threshold=0)


def build_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([("preprocessor", build_preprocessor(X)), ("model", LogisticRegression(max_iter=5000))]),
        "Gaussian Naive Bayes": Pipeline([("preprocessor", build_preprocessor(X)), ("model", GaussianNB())]),
    }


def evaluate_dataset(config: DatasetConfig, test_size: float = 0.2, random_state: int = 45) -> dict:
    """Train both models on one split and return comparable metrics."""
    X, y = load_dataset(config)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    results = {
        "dataset": config.name,
        "key": config.key,
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "classes": [str(value) for value in sorted(y.unique(), key=str)],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": {},
    }
    for model_name, model in build_models(X).items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results["models"][model_name] = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predictions)), 4),
            "precision_macro": round(float(precision_score(y_test, predictions, average="macro", zero_division=0)), 4),
            "recall_macro": round(float(recall_score(y_test, predictions, average="macro", zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_test, predictions, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=sorted(y.unique(), key=str)).tolist(),
            "classification_report": classification_report(y_test, predictions, zero_division=0),
        }
    return results


def print_results(results: dict) -> None:
    print(f"\n{results['dataset']}")
    print("-" * len(results["dataset"]))
    print(f"Rows: {results['rows']} | Features: {results['features']} | Classes: {', '.join(results['classes'])}")
    print(f"Train: {results['train_rows']} | Test: {results['test_rows']}\n")
    for model_name, metrics in results["models"].items():
        print(model_name)
        print(f"  Accuracy:          {metrics['accuracy']:.2%}")
        print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.2%}")
        print(f"  Precision (macro): {metrics['precision_macro']:.2%}")
        print(f"  Recall (macro):    {metrics['recall_macro']:.2%}")
        print(f"  F1 Score (macro):  {metrics['f1_macro']:.2%}")
        print(f"  Confusion Matrix:  {metrics['confusion_matrix']}\n")


def choose_dataset() -> DatasetConfig:
    print("\nML Classification Lab")
    print("Choose a dataset:\n")
    for number, config in enumerate(DATASETS, start=1):
        print(f"{number:>2}. {config.name}")
    while True:
        choice = input("\nEnter dataset number: ").strip()
        try:
            return get_dataset(choice)
        except ValueError:
            print(f"Please enter a number from 1 to {len(DATASETS)}.")


def run_all(save: bool = True) -> list[dict]:
    all_results = [evaluate_dataset(config) for config in DATASETS]
    if save:
        RESULTS_DIR.mkdir(exist_ok=True)
        rows = []
        for result in all_results:
            for model_name, metrics in result["models"].items():
                rows.append({"dataset": result["dataset"], "model": model_name, **{k: v for k, v in metrics.items() if k not in {"confusion_matrix", "classification_report"}}})
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "all_datasets_results.csv", index=False)
        (RESULTS_DIR / "all_datasets_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Logistic Regression and Gaussian Naive Bayes across ten datasets.")
    parser.add_argument("--dataset", help="Dataset number (1-10) or key, for example: student")
    parser.add_argument("--all", action="store_true", help="Evaluate all datasets and save results")
    args = parser.parse_args()
    if args.all:
        for result in run_all():
            print_results(result)
        print(f"Saved results to {RESULTS_DIR}")
        return
    config = get_dataset(args.dataset) if args.dataset else choose_dataset()
    print_results(evaluate_dataset(config))


if __name__ == "__main__":
    main()
