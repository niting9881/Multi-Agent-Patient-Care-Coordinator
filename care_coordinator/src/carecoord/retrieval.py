"""Retrievers over drug labels and plan documents.

``VectorSearchRetriever`` queries a Delta Sync index with managed embeddings and metadata filters.
``EmbeddingRetriever`` does the same semantic search in memory over embeddings stored in Delta
(for small corpora, or when no Vector Search endpoint is available to the user).
``KeywordRetriever`` is a dependency-free fallback used in unit tests.
"""

import math
import re
from typing import Callable, Dict, List, Optional, Sequence

RESULT_COLUMNS = ["chunk_id", "doc_id", "doc_type", "title", "plan_id", "chunk_text"]


class Retriever:
    def search(self, query: str, doc_type: str, plan_id: Optional[str] = None, k: int = 3) -> List[Dict]:
        raise NotImplementedError


class VectorSearchRetriever(Retriever):
    def __init__(self, endpoint_name: str, index_name: str):
        from databricks.vector_search.client import VectorSearchClient

        self.index = VectorSearchClient(disable_notice=True).get_index(endpoint_name=endpoint_name, index_name=index_name)

    def search(self, query, doc_type, plan_id=None, k=3):
        filters = {"doc_type": doc_type}
        if plan_id:
            filters["plan_id"] = plan_id
        res = self.index.similarity_search(query_text=query, columns=RESULT_COLUMNS, filters=filters, num_results=k)
        cols = [c["name"] for c in res["manifest"]["columns"]]
        return [dict(zip(cols, row)) for row in res.get("result", {}).get("data_array", [])]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class EmbeddingRetriever(Retriever):
    """Cosine similarity over precomputed chunk embeddings; ``embed_query`` embeds the question."""

    def __init__(self, chunks: List[Dict], embed_query: Callable[[str], List[float]], vector_column: str = "embedding"):
        self.chunks, self.embed_query, self.vector_column = chunks, embed_query, vector_column

    def search(self, query, doc_type, plan_id=None, k=3):
        qv = self.embed_query(query)
        scored = [(cosine(qv, c[self.vector_column]), c) for c in self.chunks
                  if c["doc_type"] == doc_type and (not plan_id or c["plan_id"] == plan_id)]
        scored.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        return [{**{k_: v for k_, v in c.items() if k_ != self.vector_column}, "score": round(s, 4)} for s, c in scored[:k]]


def _tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


class KeywordRetriever(Retriever):
    def __init__(self, chunks: List[Dict]):
        self.chunks = chunks

    def search(self, query, doc_type, plan_id=None, k=3):
        q = _tokens(query)
        scored = []
        for c in self.chunks:
            if c["doc_type"] != doc_type or (plan_id and c["plan_id"] != plan_id):
                continue
            overlap = len(q & _tokens(c["chunk_text"]))
            if overlap:
                scored.append((overlap, c))
        scored.sort(key=lambda x: (-x[0], x[1]["chunk_id"]))
        return [dict(c, score=float(s)) for s, c in scored[:k]]
