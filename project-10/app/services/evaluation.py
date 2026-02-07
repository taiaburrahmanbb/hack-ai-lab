"""Evaluation harness for measuring classifier accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from app.services.classifier import DistilledClassifier


def evaluate_classifier(
    classifier: DistilledClassifier,
    labeled_data: dict[str, list[str]],
    test_split: float = 0.2,
) -> dict[str, Any]:
    """Evaluate a trained classifier against held-out synthetic data.

    Splits each category's examples, runs predictions on the test portion,
    and returns detailed metrics.
    """
    test_texts: list[str] = []
    test_labels: list[str] = []

    for category, examples in labeled_data.items():
        split_idx = max(1, int(len(examples) * (1 - test_split)))
        test_texts.extend(examples[split_idx:])
        test_labels.extend([category] * len(examples[split_idx:]))

    if not test_texts:
        return {
            "accuracy": 0.0,
            "classification_report": {},
            "confusion_matrix": [],
            "class_labels": [],
            "n_samples": 0,
        }

    predictions = classifier.predict(test_texts)
    pred_labels = [p["predicted_category"] for p in predictions]

    classes = sorted(set(test_labels) | set(pred_labels))

    report = classification_report(
        test_labels,
        pred_labels,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(test_labels, pred_labels, labels=classes).tolist()
    acc = accuracy_score(test_labels, pred_labels)

    return {
        "accuracy": round(float(acc), 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "class_labels": classes,
        "n_samples": len(test_texts),
    }


def compute_agreement(
    classifier: DistilledClassifier,
    texts: list[str],
    llm_labels: list[str],
) -> dict[str, Any]:
    """Compare classifier predictions with LLM-provided labels."""
    predictions = classifier.predict(texts)
    pred_labels = [p["predicted_category"] for p in predictions]

    agreements = sum(1 for p, l in zip(pred_labels, llm_labels) if p == l)

    disagreements = [
        {"text": t, "classifier": p, "llm": l}
        for t, p, l in zip(texts, pred_labels, llm_labels)
        if p != l
    ]

    return {
        "agreement_rate": round(agreements / len(texts), 4) if texts else 0.0,
        "n_samples": len(texts),
        "agreements": agreements,
        "disagreements": disagreements[:50],  # Cap for response size
    }
