"""Embedding generation and clustering pipeline for concept discovery."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


# Lazy-loaded singleton so the model is only loaded once
_encoder: SentenceTransformer | None = None


def _get_encoder() -> SentenceTransformer:
    global _encoder
    if _encoder is None:
        _encoder = SentenceTransformer(settings.EMBEDDING_MODEL)
    return _encoder


def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Generate embeddings for a list of texts.

    Returns an ndarray of shape (len(texts), embedding_dim).
    """
    encoder = _get_encoder()
    embeddings = encoder.encode(
        texts,
        show_progress_bar=False,
        batch_size=batch_size,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings)


def cluster_texts(
    texts: list[str],
    n_clusters: int | None = None,
) -> dict[int, list[str]]:
    """Embed texts and cluster them.

    If *n_clusters* is given we use KMeans; otherwise we try HDBSCAN for
    automatic cluster count detection.
    """
    embeddings = encode_texts(texts)

    if n_clusters is not None:
        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings)
    else:
        try:
            from hdbscan import HDBSCAN

            clusterer = HDBSCAN(
                min_cluster_size=max(settings.MIN_CLUSTER_SIZE, 5),
                metric="euclidean",
            )
            labels = clusterer.fit_predict(embeddings)
        except ImportError:
            # Fallback to KMeans with a heuristic k
            from sklearn.cluster import KMeans

            k = max(2, int(np.sqrt(len(texts) / 2)))
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(embeddings)

    clusters: dict[int, list[str]] = {}
    for text, label in zip(texts, labels):
        label_int = int(label)
        if label_int == -1:
            continue  # HDBSCAN noise
        clusters.setdefault(label_int, []).append(text)

    return clusters


def reduce_for_visualization(embeddings: np.ndarray) -> np.ndarray:
    """Reduce embeddings to 2-D for plotting."""
    try:
        from umap import UMAP

        reducer = UMAP(n_components=2, metric="cosine", random_state=42)
        return reducer.fit_transform(embeddings)
    except ImportError:
        from sklearn.decomposition import PCA

        return PCA(n_components=2).fit_transform(embeddings)
