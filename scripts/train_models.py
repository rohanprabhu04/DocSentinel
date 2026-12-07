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
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Ensure repository root is importable when invoked as `python scripts/train_models.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (  # noqa: E402
    CLASSIFIER_MODEL_PATH,
    DOCUMENTS_DATASET_CSV,
    DOCUMENT_CLASSES,
    MODELS_DIR,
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
        "--classifier-out",
        type=Path,
        default=CLASSIFIER_MODEL_PATH,
        help="Destination path for doc_classifier.joblib.",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = train_classifier(dataset_path=args.dataset, output_path=args.classifier_out)

    print(f"Saved 4-class classifier -> {metrics['model_path']}")
    print(f"Train samples: {metrics['train_samples']} | Test samples: {metrics['test_samples']}")
    print(f"Test Accuracy: {metrics['accuracy']:.4f} | Test Macro-F1: {metrics['macro_f1']:.4f}")
    print("\nClassification Report (Held-Out Test Split):")
    print(metrics["report"])


if __name__ == "__main__":
    main()
