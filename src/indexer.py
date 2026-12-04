import json
from pathlib import Path
from typing import List

from src.retrievers import ControllingRetrievalEngine
from src.schemas import ControllingMetadata


def load_and_index_notes(
    data_path: Path,
    engine: ControllingRetrievalEngine,
) -> int:
    """Carrega notas de Controlling, valida metadados com Pydantic v2 e indexa no ChromaDB."""
    raw_notes: List[dict] = json.loads(data_path.read_text(encoding="utf-8"))

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[dict] = []

    for item in raw_notes:
        meta = ControllingMetadata(
            doc_id=item["doc_id"],
            fiscal_year=item["fiscal_year"],
            quarter=item["quarter"],
            business_unit=item["business_unit"],
            report_type=item["report_type"],
            metric_category=item["metric_category"],
        )
        ids.append(meta.doc_id)
        documents.append(item["text"])
        metadatas.append(meta.model_dump())

    engine.collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)
