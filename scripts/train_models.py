"""Train and package DocSentinel ML models into `models/*.joblib`.

Milestone 3 implements 4-class document classifier training (`doc_classifier.joblib`).
Milestone 4 extends this script with Isolation Forest anomaly training (`anomaly_model.joblib`).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# Ensure repository root is importable when invoked as `python scripts/train_models.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    ANOMALY_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    DOCUMENTS_DATASET_CSV,
    DOCUMENT_CLASSES,
    MODELS_DIR,
    SEEDED_HISTORY_CSV,
)
from src.risk_engine import (  # noqa: E402
    build_global_anomaly_features,
    build_vendor_anomaly_features,
)

RANDOM_SEED = 42
TEST_SPLIT_SIZE = 0.20


def build_classifier_pipeline() -> Pipeline:
    """Construct the TF-IDF + calibrated LinearSVC 4-class document classifier.

    LinearSVC separates sparse TF-IDF document features reliably on CPU, and
    5-fold Platt scaling (`CalibratedClassifierCV`) converts raw margins into
    calibrated probabilities so `< 0.60` low-confidence checks behave predictably.
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        max_features=10000,
    )
    base_svc = LinearSVC(C=0.5, random_state=RANDOM_SEED)
    calibrated_clf = CalibratedClassifierCV(estimator=base_svc, cv=5, method="sigmoid")
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("classifier", calibrated_clf),
        ]
    )


def train_classifier(
    dataset_path: Path = DOCUMENTS_DATASET_CSV,
    output_path: Path = CLASSIFIER_MODEL_PATH,
    test_size: float = TEST_SPLIT_SIZE,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train the 4-class document classifier, evaluate on held-out split, and save artifact."""
    resolved_csv = Path(dataset_path)
    if not resolved_csv.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {resolved_csv}. "
            "Run `python scripts/generate_dataset.py` first."
        )

    df = pd.read_csv(resolved_csv)
    if df.empty or not {"text", "label"}.issubset(df.columns):
        raise ValueError("Dataset CSV must be non-empty and contain 'text' and 'label' columns.")

    texts = df["text"].fillna("").astype(str)
    labels = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipeline = build_classifier_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    report_text = classification_report(
        y_test,
        y_pred,
        labels=list(DOCUMENT_CLASSES),
        digits=4,
    )

    resolved_out = Path(output_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": pipeline,
        "classes": list(pipeline.classes_),
        "test_size": test_size,
        "random_state": random_state,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }
    joblib.dump(artifact, resolved_out)

    return {
        "model_path": resolved_out,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "report": report_text,
    }


def train_anomaly_model(
    history_path: Path = SEEDED_HISTORY_CSV,
    output_path: Path = ANOMALY_MODEL_PATH,
    contamination: float = 0.03,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train vendor-relative and global cold-start Isolation Forest models."""
    resolved_csv = Path(history_path)
    if not resolved_csv.exists():
        raise FileNotFoundError(
            f"Seeded vendor history CSV not found at {resolved_csv}. "
            "Run `python scripts/generate_dataset.py` first."
        )

    df = pd.read_csv(resolved_csv)
    if df.empty or not {"vendor_name", "total_amount"}.issubset(df.columns):
        raise ValueError(
            "Seeded history CSV must be non-empty and contain 'vendor_name' and 'total_amount'."
        )

    all_amounts = df["total_amount"].astype(float).to_numpy()
    global_median = float(np.median(all_amounts))
    global_mean = float(np.mean(all_amounts))
    global_std = float(np.std(all_amounts, ddof=1)) if len(all_amounts) > 1 else global_mean * 0.25

    vendor_rows: list[list[float]] = []
    global_rows: list[list[float]] = []

    for vendor_name, group in df.groupby("vendor_name", sort=True):
        amounts = group["total_amount"].astype(float).tolist()
        for idx, amount in enumerate(amounts):
            others = [val for j, val in enumerate(amounts) if j != idx]
            if others:
                v_mean = float(np.mean(others))
                v_std = float(np.std(others, ddof=1)) if len(others) > 1 else v_mean * 0.10
                v_max = float(np.max(others))
            else:
                v_mean, v_std, v_max = global_mean, global_std, float(np.max(all_amounts))

            vendor_rows.append(build_vendor_anomaly_features(amount, v_mean, v_std, v_max))
            global_rows.append(build_global_anomaly_features(amount, global_median))

    X_vendor = np.asarray(vendor_rows, dtype=float)
    vendor_scaler = StandardScaler()
    X_vendor_scaled = vendor_scaler.fit_transform(X_vendor)
    vendor_model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
    )
    vendor_model.fit(X_vendor_scaled)
    vendor_preds = vendor_model.predict(X_vendor_scaled)
    vendor_scores = vendor_model.decision_function(X_vendor_scaled)

    X_global = np.asarray(global_rows, dtype=float)
    global_scaler = StandardScaler()
    X_global_scaled = global_scaler.fit_transform(X_global)
    global_model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
    )
    global_model.fit(X_global_scaled)
    global_scores = global_model.decision_function(X_global_scaled)

    resolved_out = Path(output_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "vendor_scaler": vendor_scaler,
        "vendor_model": vendor_model,
        "global_scaler": global_scaler,
        "global_model": global_model,
        "global_median": global_median,
        "global_mean": global_mean,
        "global_std": global_std,
        "vendor_feature_names": [
            "log_amount",
            "amount_to_vendor_mean",
            "abs_z_score",
            "amount_to_vendor_max",
        ],
        "global_feature_names": ["log_amount", "amount_to_global_median"],
        "vendor_score_min": float(np.min(vendor_scores)),
        "vendor_score_max": float(np.max(vendor_scores)),
        "global_score_min": float(np.min(global_scores)),
        "training_rows": int(len(df)),
        "contamination": contamination,
        "random_state": random_state,
    }
    joblib.dump(artifact, resolved_out)

    return {
        "model_path": resolved_out,
        "training_rows": int(len(df)),
        "inlier_rate": float(np.mean(vendor_preds == 1)),
        "mean_decision_score": float(np.mean(vendor_scores)),
    }


def main() -> None:
    """CLI entry point for training DocSentinel ML artifacts."""
    parser = argparse.ArgumentParser(description="Train DocSentinel ML models.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DOCUMENTS_DATASET_CSV,
        help="Path to the labeled 4-class documents CSV.",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=SEEDED_HISTORY_CSV,
        help="Path to the seeded vendor history CSV.",
    )
    parser.add_argument(
        "--classifier-out",
        type=Path,
        default=CLASSIFIER_MODEL_PATH,
        help="Destination path for doc_classifier.joblib.",
    )
    parser.add_argument(
        "--anomaly-out",
        type=Path,
        default=ANOMALY_MODEL_PATH,
        help="Destination path for anomaly_model.joblib.",
    )
    parser.add_argument(
        "--classifier-only",
        action="store_true",
        help="Train only the 4-class document classifier.",
    )
    parser.add_argument(
        "--anomaly-only",
        action="store_true",
        help="Train only the Isolation Forest anomaly model.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    run_clf = not args.anomaly_only
    run_anom = not args.classifier_only

    if run_clf:
        metrics = train_classifier(dataset_path=args.dataset, output_path=args.classifier_out)
        print(f"Saved 4-class classifier -> {metrics['model_path']}")
        print(
            f"Train samples: {metrics['train_samples']} | Test samples: {metrics['test_samples']}"
        )
        print(
            f"Test Accuracy: {metrics['accuracy']:.4f} | Test Macro-F1: {metrics['macro_f1']:.4f}"
        )
        print("\nClassification Report (Held-Out Test Split):")
        print(metrics["report"])

    if run_anom:
        anom_metrics = train_anomaly_model(
            history_path=args.history, output_path=args.anomaly_out
        )
        print(f"Saved anomaly model -> {anom_metrics['model_path']}")
        print(
            f"Training rows: {anom_metrics['training_rows']} | "
            f"Baseline inlier rate: {anom_metrics['inlier_rate']:.4f} | "
            f"Mean decision score: {anom_metrics['mean_decision_score']:.4f}"
        )


if __name__ == "__main__":
    main()
