# Project #10 — Knowledge Distillation Framework

## Overview

**Goal:** Train text classifiers with minimal (or zero) ground truth data by using LLM-generated synthetic examples as training labels.

**Core Idea:** Instead of spending weeks on manual labeling, we leverage a taxonomy/hierarchy of categories, ask an LLM to generate representative examples for each category, embed those examples, and train a lightweight linear classifier on the synthetic labels. The classifier then runs at production speed and cost — no LLM needed at inference time.

**Team:** Taiabur + Hasnat (Lead)

> *"The cool thing about Converseo was that it could train a classifier with almost no ground truth data... use the output of the LLM as the thing to train the linear classifier."* — Paul Burkard

---

## Problem Statement

- Manual data labeling is expensive, slow (weeks), and doesn't scale.
- Existing cohort/narrative taxonomies have categories defined but no labeled training data.
- LLMs are accurate but too slow and costly for high-volume real-time classification.
- We need a system that bridges the gap: **LLM-quality labels at classifier speed.**

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  KNOWLEDGE DISTILLATION PIPELINE         │
│                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌───────────┐  │
│  │  Taxonomy /   │───▶│  LLM Example │───▶│ Embedding │  │
│  │  Hierarchy    │    │  Generator   │    │ Pipeline   │  │
│  └──────────────┘    └──────────────┘    └─────┬─────┘  │
│                                                │        │
│                                          ┌─────▼─────┐  │
│  ┌──────────────┐    ┌──────────────┐    │ Embedding  │  │
│  │  Evaluation   │◀───│   Linear     │◀───│ Clustering │  │
│  │  Harness      │    │  Classifier  │    │ (Concept   │  │
│  └──────────────┘    └──────────────┘    │ Discovery) │  │
│                                          └───────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## Technical Components (Step by Step)

### Step 1: Taxonomy Input & Category Definition

**What:** Define the categories/labels the classifier needs to learn.

**Input Format:** A structured hierarchy (JSON/YAML) of narrative or cohort categories.

```yaml
# taxonomy.yaml
categories:
  - name: "Economic Anxiety"
    description: "Concerns about personal or national economic conditions"
    parent: "Financial Narratives"
    keywords: ["inflation", "recession", "cost of living"]

  - name: "Climate Urgency"
    description: "Urgency around climate change action"
    parent: "Environmental Narratives"
    keywords: ["emissions", "global warming", "net zero"]

  - name: "Tech Optimism"
    description: "Positive outlook on technology solving societal problems"
    parent: "Technology Narratives"
    keywords: ["AI", "automation", "innovation"]
```

**Technical Details:**
- Support hierarchical (parent/child) and flat category structures
- Each category needs: `name`, `description`, optional `keywords` and `examples`
- Validate schema on load (use `pydantic` or `jsonschema`)

---

### Step 2: Embedding Clustering Pipeline (Concept Discovery)

**What:** Before generating examples, discover latent concepts in existing raw data to refine categories.

**How it works:**
1. Take a sample of raw text data (e.g., social media posts, articles)
2. Generate embeddings using a sentence transformer model
3. Cluster embeddings using HDBSCAN or K-Means
4. Inspect cluster centroids to discover natural groupings
5. Map clusters to taxonomy categories (or discover new ones)

**Technical Stack:**
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (fast, 384-dim) or `text-embedding-3-small` (OpenAI)
- **Clustering:** `HDBSCAN` for variable-density clusters, `K-Means` for fixed-k
- **Dimensionality Reduction:** `UMAP` for visualization, `PCA` for speed

**Code Structure:**

```python
# embeddings/cluster_pipeline.py

import numpy as np
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from umap import UMAP

class ConceptDiscoveryPipeline:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)
        self.reducer = UMAP(n_components=2, metric="cosine")
        self.clusterer = HDBSCAN(min_cluster_size=10, metric="euclidean")

    def encode(self, texts: list[str]) -> np.ndarray:
        """Generate embeddings for input texts."""
        return self.encoder.encode(texts, show_progress_bar=True, batch_size=64)

    def cluster(self, embeddings: np.ndarray) -> np.ndarray:
        """Cluster embeddings and return cluster labels."""
        reduced = self.reducer.fit_transform(embeddings)
        labels = self.clusterer.fit_predict(reduced)
        return labels

    def discover_concepts(self, texts: list[str]) -> dict:
        """End-to-end: embed, cluster, return grouped texts."""
        embeddings = self.encode(texts)
        labels = self.cluster(embeddings)
        clusters = {}
        for text, label in zip(texts, labels):
            clusters.setdefault(int(label), []).append(text)
        return clusters
```

**Output:** A mapping of cluster IDs to text samples, which helps validate or extend the taxonomy.

---

### Step 3: LLM-Based N-Shot Example Generation

**What:** For each category in the taxonomy, use an LLM to generate N synthetic examples that represent that category.

**How it works:**
1. For each category, construct a prompt with the category name, description, keywords, and a few seed examples (if available)
2. Ask the LLM to generate N diverse examples
3. Store generated examples with their category label

**Prompt Template:**

```
You are a data labeling assistant. Generate {n} diverse, realistic examples
of text that belong to the following category.

Category: {category_name}
Description: {category_description}
Keywords: {keywords}

Requirements:
- Each example should be 1-3 sentences
- Vary the tone (formal, casual, emotional, analytical)
- Vary the perspective (first person, third person, news-style)
- Make them realistic — they should look like real social media posts or articles
- Do NOT include the category name explicitly in the examples

Generate {n} examples, one per line:
```

**Technical Stack:**
- **LLM:** Claude (via Anthropic API) or GPT-4 (via OpenAI API)
- **Batching:** Process categories in parallel with async calls
- **Rate Limiting:** Implement exponential backoff and token budgeting

**Code Structure:**

```python
# generation/example_generator.py

import asyncio
from anthropic import AsyncAnthropic

class ExampleGenerator:
    def __init__(self, model: str = "claude-sonnet-4-20250514"):
        self.client = AsyncAnthropic()
        self.model = model

    async def generate_for_category(
        self, category: dict, n_examples: int = 100
    ) -> list[str]:
        """Generate n synthetic examples for a single category."""
        prompt = self._build_prompt(category, n_examples)
        response = await self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
        )
        examples = self._parse_examples(response.content[0].text)
        return examples

    async def generate_all(
        self, taxonomy: list[dict], n_per_category: int = 100
    ) -> dict[str, list[str]]:
        """Generate examples for all categories in parallel."""
        tasks = [
            self.generate_for_category(cat, n_per_category)
            for cat in taxonomy
        ]
        results = await asyncio.gather(*tasks)
        return {
            cat["name"]: examples
            for cat, examples in zip(taxonomy, results)
        }

    def _build_prompt(self, category: dict, n: int) -> str:
        return f"""Generate {n} diverse, realistic text examples for:
Category: {category['name']}
Description: {category['description']}
Keywords: {', '.join(category.get('keywords', []))}

One example per line. Make them realistic and varied."""

    def _parse_examples(self, raw_text: str) -> list[str]:
        lines = [l.strip() for l in raw_text.strip().split("\n") if l.strip()]
        # Remove numbering like "1." or "- "
        cleaned = []
        for line in lines:
            if line[0].isdigit() and "." in line[:4]:
                line = line.split(".", 1)[1].strip()
            elif line.startswith("- "):
                line = line[2:]
            cleaned.append(line)
        return cleaned
```

**Output:** A labeled dataset: `{category_name: [example1, example2, ..., example100]}`

**Scale:** 10 categories x 100 examples = 1,000 labeled training samples generated in ~5 minutes.

---

### Step 4: Linear Classifier Training

**What:** Train a fast, lightweight classifier on the LLM-generated synthetic labels.

**How it works:**
1. Take all generated examples with their category labels
2. Encode them into embeddings (same model as Step 2)
3. Train a linear classifier (Logistic Regression or Linear SVM) on embeddings
4. The classifier learns the decision boundaries in embedding space

**Why Linear?**
- Extremely fast inference (microseconds per prediction)
- Works well on top of good embeddings
- No GPU needed at inference time
- Easy to interpret and debug

**Technical Stack:**
- **Embeddings:** Same `sentence-transformers` model from Step 2
- **Classifier:** `sklearn.linear_model.LogisticRegression` or `sklearn.svm.LinearSVC`
- **Serialization:** `joblib` for model persistence

**Code Structure:**

```python
# training/classifier.py

import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer

class DistilledClassifier:
    def __init__(self, encoder_name: str = "all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(encoder_name)
        self.classifier = LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
        )
        self.label_encoder = LabelEncoder()

    def train(self, labeled_data: dict[str, list[str]], test_size: float = 0.2):
        """Train classifier on LLM-generated labeled data."""
        texts, labels = [], []
        for category, examples in labeled_data.items():
            texts.extend(examples)
            labels.extend([category] * len(examples))

        # Encode texts to embeddings
        embeddings = self.encoder.encode(texts, show_progress_bar=True)

        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, encoded_labels, test_size=test_size,
            stratify=encoded_labels, random_state=42
        )

        # Train
        self.classifier.fit(X_train, y_train)

        # Evaluate
        train_acc = self.classifier.score(X_train, y_train)
        test_acc = self.classifier.score(X_test, y_test)

        return {
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_classes": len(self.label_encoder.classes_),
        }

    def predict(self, texts: list[str]) -> list[dict]:
        """Predict categories for new texts."""
        embeddings = self.encoder.encode(texts)
        probs = self.classifier.predict_proba(embeddings)
        predictions = []
        for i, text in enumerate(texts):
            pred_idx = np.argmax(probs[i])
            predictions.append({
                "text": text,
                "category": self.label_encoder.inverse_transform([pred_idx])[0],
                "confidence": float(probs[i][pred_idx]),
                "all_scores": {
                    self.label_encoder.inverse_transform([j])[0]: float(probs[i][j])
                    for j in range(len(probs[i]))
                },
            })
        return predictions

    def save(self, path: str):
        joblib.dump({
            "classifier": self.classifier,
            "label_encoder": self.label_encoder,
            "encoder_name": self.encoder._model_card_vars.get("name", "all-MiniLM-L6-v2"),
        }, path)

    @classmethod
    def load(cls, path: str) -> "DistilledClassifier":
        data = joblib.load(path)
        instance = cls(encoder_name=data["encoder_name"])
        instance.classifier = data["classifier"]
        instance.label_encoder = data["label_encoder"]
        return instance
```

**Training Time:** ~2 hours end-to-end (including embedding generation) for 1,000 examples.

---

### Step 5: Evaluation Harness

**What:** Measure how well the distilled classifier performs, especially compared to direct LLM classification.

**Metrics:**
- **Accuracy** — overall correctness
- **Precision / Recall / F1** — per-category performance
- **Confusion Matrix** — where the classifier gets confused
- **LLM Agreement** — how often the classifier agrees with the LLM on held-out data

**Code Structure:**

```python
# evaluation/harness.py

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)
import json

class EvaluationHarness:
    def __init__(self, classifier, llm_client=None):
        self.classifier = classifier
        self.llm_client = llm_client

    def evaluate_on_synthetic(self, labeled_data: dict, test_split: float = 0.2):
        """Evaluate on held-out synthetic data."""
        # Split each category's examples
        test_texts, test_labels = [], []
        for cat, examples in labeled_data.items():
            split_idx = int(len(examples) * (1 - test_split))
            test_texts.extend(examples[split_idx:])
            test_labels.extend([cat] * len(examples[split_idx:]))

        predictions = self.classifier.predict(test_texts)
        pred_labels = [p["category"] for p in predictions]

        report = classification_report(
            test_labels, pred_labels, output_dict=True
        )
        cm = confusion_matrix(test_labels, pred_labels).tolist()
        accuracy = accuracy_score(test_labels, pred_labels)

        return {
            "accuracy": accuracy,
            "classification_report": report,
            "confusion_matrix": cm,
            "n_samples": len(test_texts),
        }

    async def evaluate_llm_agreement(self, sample_texts: list[str]):
        """Compare classifier predictions with LLM predictions."""
        classifier_preds = self.classifier.predict(sample_texts)
        # Get LLM predictions for the same texts
        llm_preds = await self._get_llm_predictions(sample_texts)

        agreements = sum(
            1 for c, l in zip(classifier_preds, llm_preds)
            if c["category"] == l
        )
        return {
            "agreement_rate": agreements / len(sample_texts),
            "n_samples": len(sample_texts),
            "disagreements": [
                {"text": t, "classifier": c["category"], "llm": l}
                for t, c, l in zip(sample_texts, classifier_preds, llm_preds)
                if c["category"] != l
            ],
        }

    def generate_report(self, results: dict, output_path: str = "eval_report.json"):
        """Save evaluation results to a JSON report."""
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
```

---

### Step 6: Integration with Existing Taxonomies

**What:** Plug the trained classifier into existing cohort/narrative taxonomy systems.

**Integration Points:**
- Load taxonomy definitions from the existing system
- Export trained models in a format the production pipeline can consume
- Provide a REST API or function interface for real-time classification

```python
# integration/taxonomy_connector.py

class TaxonomyConnector:
    def __init__(self, taxonomy_source: str):
        """Load taxonomy from existing system (DB, API, or file)."""
        self.taxonomy = self._load_taxonomy(taxonomy_source)

    def to_distillation_format(self) -> list[dict]:
        """Convert existing taxonomy to format needed by the pipeline."""
        categories = []
        for node in self.taxonomy:
            categories.append({
                "name": node["label"],
                "description": node.get("description", ""),
                "keywords": node.get("keywords", []),
                "parent": node.get("parent_label", None),
            })
        return categories

    def validate_classifier_coverage(self, classifier) -> dict:
        """Check that the classifier covers all taxonomy categories."""
        classifier_cats = set(classifier.label_encoder.classes_)
        taxonomy_cats = set(node["label"] for node in self.taxonomy)
        return {
            "covered": classifier_cats & taxonomy_cats,
            "missing_from_classifier": taxonomy_cats - classifier_cats,
            "extra_in_classifier": classifier_cats - taxonomy_cats,
        }
```

---

## End-to-End Pipeline (Full Run)

```python
# main.py — Full Knowledge Distillation Pipeline

import asyncio
import yaml

async def run_pipeline():
    # 1. Load taxonomy
    with open("taxonomy.yaml") as f:
        taxonomy = yaml.safe_load(f)["categories"]
    print(f"Loaded {len(taxonomy)} categories")

    # 2. (Optional) Discover concepts from raw data
    pipeline = ConceptDiscoveryPipeline()
    raw_texts = load_raw_texts("data/raw_samples.jsonl")
    clusters = pipeline.discover_concepts(raw_texts)
    print(f"Discovered {len(clusters)} natural clusters")

    # 3. Generate synthetic examples
    generator = ExampleGenerator()
    labeled_data = await generator.generate_all(taxonomy, n_per_category=100)
    print(f"Generated {sum(len(v) for v in labeled_data.values())} examples")

    # 4. Train classifier
    classifier = DistilledClassifier()
    metrics = classifier.train(labeled_data)
    print(f"Classifier accuracy: {metrics['test_accuracy']:.2%}")

    # 5. Evaluate
    harness = EvaluationHarness(classifier)
    results = harness.evaluate_on_synthetic(labeled_data)
    harness.generate_report(results)
    print(f"Evaluation complete: {results['accuracy']:.2%} accuracy")

    # 6. Save model
    classifier.save("models/distilled_classifier.joblib")
    print("Model saved!")

asyncio.run(run_pipeline())
```

---

## Directory Structure

```
knowledge-distillation/
├── config/
│   └── taxonomy.yaml              # Category definitions
├── embeddings/
│   └── cluster_pipeline.py        # Concept discovery
├── generation/
│   └── example_generator.py       # LLM example generation
├── training/
│   └── classifier.py              # Linear classifier
├── evaluation/
│   └── harness.py                 # Eval metrics & reports
├── integration/
│   └── taxonomy_connector.py      # Existing system integration
├── models/                        # Saved trained models
├── data/                          # Raw data & generated examples
├── main.py                        # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## Dependencies

```
sentence-transformers>=2.2.0
anthropic>=0.18.0
scikit-learn>=1.3.0
hdbscan>=0.8.33
umap-learn>=0.5.4
numpy>=1.24.0
pydantic>=2.0.0
joblib>=1.3.0
pyyaml>=6.0
```

---

## Demo Script

```
1. Show the taxonomy (10 narrative categories)
2. Run the LLM generator → 100 examples per category (live or pre-cached)
3. Show sample generated examples for 2-3 categories
4. Train the classifier (~2 min on pre-generated data)
5. Show accuracy: target 85%+
6. Live classify a few new texts → show predicted category + confidence
7. Show evaluation report (precision/recall per category)
8. Compare: "This took 2 hours. Manual labeling would take 2 weeks."
```

---

## Success Criteria

| Metric                     | Target    |
| -------------------------- | --------- |
| Classifier accuracy        | ≥ 85%     |
| LLM agreement rate         | ≥ 80%     |
| End-to-end pipeline time   | ≤ 2 hours |
| Categories supported       | 10+       |
| Manual labels required     | 0         |
