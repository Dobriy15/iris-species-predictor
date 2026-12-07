import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
SELECTION_METRIC = "f1_macro"
TIE_BREAKER_METRIC = "roc_auc_ovr_macro"
RANDOM_STATE = 42
SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
]

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator_class: type[BaseEstimator]
    params: dict[str, Any]
    scaled: bool
    calibrated: bool = False


@dataclass
class RunResult:
    name: str
    model: BaseEstimator
    metrics: dict[str, float]
    run_id: str
    model_uri: str


CANDIDATES = [
    Candidate(
        "Random Forest",
        RandomForestClassifier,
        {"n_estimators": 200, "max_depth": None, "random_state": RANDOM_STATE},
        scaled=False,
    ),
    Candidate(
        "Logistic Regression",
        LogisticRegression,
        {"C": 1.0, "max_iter": 1000},
        scaled=True,
    ),
    Candidate(
        "SVM",
        SVC,
        {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
        scaled=True,
        calibrated=True,
    ),
    Candidate(
        "KNN",
        KNeighborsClassifier,
        {"n_neighbors": 5, "weights": "uniform"},
        scaled=True,
    ),
]


def split_data():
    iris = load_iris()
    X_train, X_rest, y_train, y_rest = train_test_split(
        iris.data, iris.target, test_size=0.4, stratify=iris.target, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=RANDOM_STATE
    )
    return iris, X_train, X_val, X_test, y_train, y_val, y_test


def build_model(candidate: Candidate) -> BaseEstimator:
    estimator = candidate.estimator_class(**candidate.params)
    if candidate.calibrated:
        estimator = CalibratedClassifierCV(estimator, ensemble=False)
    return make_pipeline(StandardScaler(), estimator) if candidate.scaled else estimator


def evaluate(model: BaseEstimator, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    y_pred = model.predict(X)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "precision_macro": precision_score(y, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, y_pred, average="macro", zero_division=0),
    }
    if hasattr(model, "predict_proba"):
        metrics["roc_auc_ovr_macro"] = roc_auc_score(
            y, model.predict_proba(X), multi_class="ovr", average="macro"
        )
    return {key: round(float(value), 4) for key, value in metrics.items()}


def save_confusion_matrix(y_true, y_pred, labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=labels, cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def train_candidate(candidate: Candidate, data, labels: list[str]) -> RunResult:
    X_train, X_val, y_train, y_val = data
    model = build_model(candidate)

    with mlflow.start_run(run_name=candidate.name) as run:
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_val, y_val)
        y_pred = model.predict(X_val)

        mlflow.log_params(candidate.params)
        mlflow.log_param("scaler", "StandardScaler" if candidate.scaled else "none")
        mlflow.log_param("probability_calibration", "sigmoid" if candidate.calibrated else "none")
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "model_name": candidate.name,
                "version": PROJECT_VERSION,
                "evaluation_split": "validation",
                "selection_metric": SELECTION_METRIC,
            }
        )
        if "roc_auc_ovr_macro" not in metrics:
            mlflow.set_tag("roc_auc", "not calculated: no predict_proba")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            matrix_path = tmp_dir / "confusion_matrix.png"
            report_path = tmp_dir / "classification_report.txt"
            model_path = tmp_dir / "model.joblib"

            save_confusion_matrix(y_val, y_pred, labels, f"{candidate.name} (validation)", matrix_path)
            report_path.write_text(
                classification_report(y_val, y_pred, target_names=labels, digits=4), encoding="utf-8"
            )
            joblib.dump(model, model_path)

            mlflow.log_artifact(str(matrix_path))
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(model_path))

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_val, y_pred),
            input_example=X_val[:2],
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    return RunResult(candidate.name, model, metrics, run.info.run_id, model_info.model_uri)


def select_winner(results: list[RunResult]) -> RunResult:
    def score(result: RunResult) -> tuple[float, float]:
        return result.metrics[SELECTION_METRIC], result.metrics.get(TIE_BREAKER_METRIC, float("-inf"))

    winner = max(results, key=score)
    tied = [result.name for result in results if result.metrics[SELECTION_METRIC] == winner.metrics[SELECTION_METRIC]]
    if len(tied) > 1:
        print(
            f"\nTie on {SELECTION_METRIC} between {', '.join(tied)}: "
            f"resolved by {TIE_BREAKER_METRIC}, then by candidate order"
        )
    return winner


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    iris, X_train, X_val, X_test, y_train, y_val, y_test = split_data()
    labels = [str(name) for name in iris.target_names]
    print(f"Split: {len(X_train)} train / {len(X_val)} validation / {len(X_test)} test")
    print(f"Models are compared on the validation split by {SELECTION_METRIC}\n")

    results = [
        train_candidate(candidate, (X_train, X_val, y_train, y_val), labels) for candidate in CANDIDATES
    ]

    print(f"{'Model':<20} {'Accuracy':>9} {'F1-macro':>9} {'ROC-AUC':>9}  Run ID")
    for result in results:
        roc_auc = result.metrics.get(TIE_BREAKER_METRIC)
        roc_auc_text = f"{roc_auc:>9.4f}" if roc_auc is not None else f"{'n/a':>9}"
        print(
            f"{result.name:<20} {result.metrics['accuracy']:>9.4f} "
            f"{result.metrics['f1_macro']:>9.4f} {roc_auc_text}  {result.run_id}"
        )

    winner = select_winner(results)
    test_metrics = evaluate(winner.model, X_test, y_test)

    with mlflow.start_run(run_id=winner.run_id):
        mlflow.log_metrics({f"test_{key}": value for key, value in test_metrics.items()})
        mlflow.set_tag("selected", "true")

    model_version = mlflow.register_model(winner.model_uri, REGISTERED_MODEL_NAME)

    APP_DIR.mkdir(exist_ok=True)
    joblib.dump(winner.model, MODEL_PATH)
    metadata = {
        "best_model": winner.name,
        "version": PROJECT_VERSION,
        "mlflow_run_id": winner.run_id,
        "selection_metric": SELECTION_METRIC,
        "tie_breaker_metric": TIE_BREAKER_METRIC,
        "evaluation_split": "validation",
        "metrics": winner.metrics,
        "test_metrics": test_metrics,
        "registered_model": {"name": REGISTERED_MODEL_NAME, "version": int(model_version.version)},
        "model_sha256": file_sha256(MODEL_PATH),
    }
    META_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    sample = [[5.1, 3.5, 1.4, 0.2]]
    prediction = labels[int(joblib.load(MODEL_PATH).predict(sample)[0])]

    print(f"\nBest model: {winner.name} ({SELECTION_METRIC} = {winner.metrics[SELECTION_METRIC]:.4f})")
    print(f"Test accuracy of the best model: {test_metrics['accuracy']:.4f}")
    print(f"Registered: {REGISTERED_MODEL_NAME} version {model_version.version}")
    print(f"Saved {MODEL_PATH.relative_to(APP_DIR.parent)} and {META_PATH.relative_to(APP_DIR.parent)}")
    print(f"Check prediction for {sample[0]}: {prediction}")


if __name__ == "__main__":
    main()
