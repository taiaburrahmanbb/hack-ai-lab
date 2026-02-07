"""Linear classifier training on LLM-generated synthetic labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from app.config import settings
from app.services.embeddings import encode_texts


class DistilledClassifier:
    """Lightweight linear classifier that sits on top of sentence embeddings."""

    def __init__(self) -> None:
        self.classifier = LogisticRegression(
            max_iter=settings.CLASSIFIER_MAX_ITER,
            C=settings.CLASSIFIER_C,
            class_weight="balanced",
            solver="lbfgs",
        )
        self.label_encoder = LabelEncoder()
        self._is_trained = False

    # ── Training ──────────────────────────────────────────────────────

    def train(
        self,
        labeled_data: dict[str, list[str]],
        test_split: float = 0.2,
    ) -> dict[str, Any]:
        """Train on {category: [texts]} mapping. Returns metrics dict."""
        texts: list[str] = []
        labels: list[str] = []
        for category, examples in labeled_data.items():
            texts.extend(examples)
            labels.extend([category] * len(examples))

        embeddings = encode_texts(texts)
        encoded_labels = self.label_encoder.fit_transform(labels)

        X_train, X_test, y_train, y_test = train_test_split(
            embeddings,
            encoded_labels,
            test_size=test_split,
            stratify=encoded_labels,
            random_state=42,
        )

        self.classifier.fit(X_train, y_train)
        self._is_trained = True

        train_acc = float(self.classifier.score(X_train, y_train))
        test_acc = float(self.classifier.score(X_test, y_test))

        # Per-class metrics
        from sklearn.metrics import classification_report, confusion_matrix

        y_pred = self.classifier.predict(X_test)
        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred).tolist()

        per_class = {}
        for cls_name in self.label_encoder.classes_:
            info = report.get(cls_name, {})
            per_class[cls_name] = {
                "precision": round(info.get("precision", 0.0), 4),
                "recall": round(info.get("recall", 0.0), 4),
                "f1": round(info.get("f1-score", 0.0), 4),
                "support": int(info.get("support", 0)),
            }

        return {
            "train_accuracy": round(train_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_classes": len(self.label_encoder.classes_),
            "per_class": per_class,
            "confusion_matrix": cm,
            "class_labels": list(self.label_encoder.classes_),
        }

    # ── Prediction ────────────────────────────────────────────────────

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        """Return predictions with confidence scores."""
        if not self._is_trained:
            raise RuntimeError("Classifier has not been trained yet.")

        embeddings = encode_texts(texts)
        probs = self.classifier.predict_proba(embeddings)
        classes = self.label_encoder.classes_

        results: list[dict[str, Any]] = []
        for i, text in enumerate(texts):
            idx = int(np.argmax(probs[i]))
            results.append({
                "text": text,
                "predicted_category": classes[idx],
                "confidence": round(float(probs[i][idx]), 4),
                "all_scores": {
                    classes[j]: round(float(probs[i][j]), 4) for j in range(len(classes))
                },
            })
        return results

    # ── Persistence ───────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifier": self.classifier,
                "label_encoder": self.label_encoder,
                "embedding_model": settings.EMBEDDING_MODEL,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "DistilledClassifier":
        data = joblib.load(path)
        instance = cls()
        instance.classifier = data["classifier"]
        instance.label_encoder = data["label_encoder"]
        instance._is_trained = True
        return instance
