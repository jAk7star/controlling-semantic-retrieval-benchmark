from typing import Any, Dict, List
import chromadb

from src.schemas import QuerySemanticFilter


class ControllingRetrievalEngine:
    def __init__(self, collection_name: str = "controlling_docs", client: chromadb.ClientAPI | None = None):
        self.client = client or chromadb.Client()
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def retrieve_vector_only(self, query: str, top_k: int = 2) -> List[Dict[str, Any]]:
        """Abordagem A: Busca puramente por similaridade semântica (suscetível a mistura de anos/unidades)."""
        results = self.collection.query(query_texts=[query], n_results=top_k)
        return [
            {"id": doc_id, "doc": doc, "metadata": meta}
            for doc_id, doc, meta in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0]
            )
        ]

    def retrieve_semantic_hybrid(
        self, query: str, semantic_filter: QuerySemanticFilter, top_k: int = 2
    ) -> List[Dict[str, Any]]:
        """Abordagem B: Busca vetorial restrita por metadados semânticos estruturados."""
        conditions = [
            {k: v} for k, v in semantic_filter.model_dump(exclude_none=True).items()
        ]
        where_clause = (
            {"$and": conditions}
            if len(conditions) > 1
            else (conditions[0] if conditions else None)
        )

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where_clause,
        )
        return [
            {"id": doc_id, "doc": doc, "metadata": meta}
            for doc_id, doc, meta in zip(
                results["ids"][0], results["documents"][0], results["metadatas"][0]
            )
        ]
