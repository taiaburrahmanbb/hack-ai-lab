"""API routes for concept discovery via clustering."""

from fastapi import APIRouter

from app.models.schemas import ClusterRequest, ClusterResult
from app.services.embeddings import cluster_texts

router = APIRouter(prefix="/api/clustering", tags=["Clustering"])


@router.post("/", response_model=ClusterResult)
async def discover_concepts(payload: ClusterRequest):
    """Cluster texts to discover latent concepts."""
    clusters = cluster_texts(payload.texts, n_clusters=payload.n_clusters)

    cluster_infos = []
    for cid in sorted(clusters.keys()):
        members = clusters[cid]
        cluster_infos.append({
            "cluster_id": cid,
            "size": len(members),
            "sample_texts": members[:10],  # First 10 as preview
        })

    return {
        "n_clusters": len(cluster_infos),
        "clusters": cluster_infos,
        "total_texts": sum(c["size"] for c in cluster_infos),
    }
