"""Read-only Model Context Protocol (MCP) adapter for Controlling notes retrieval.

Wraps the existing hybrid ChromaDB retriever (`src/retrievers.py`), indexer
(`src/indexer.py`), and Pydantic v2 schemas (`src/schemas.py`) without modifying them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import ValidationError

from src.indexer import load_and_index_notes
from src.retrievers import ControllingRetrievalEngine
from src.schemas import ControllingMetadata, QuerySemanticFilter

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NOTES_PATH = ROOT_DIR / "data" / "controlling_notes.json"

mcp = FastMCP("controlling-semantic-retrieval")

_engine: ControllingRetrievalEngine | None = None


def get_engine() -> ControllingRetrievalEngine:
    """Lazily initialize and populate the in-memory ChromaDB collection."""
    global _engine
    if _engine is None:
        engine = ControllingRetrievalEngine()
        load_and_index_notes(DEFAULT_NOTES_PATH, engine)
        _engine = engine
    return _engine


def _format_title(metadata: dict[str, Any], doc_id: str) -> str:
    bu = str(metadata.get("business_unit", "")).replace("_", " ").strip()
    metric = str(metadata.get("metric_category", "")).replace("_", " ").strip()
    quarter = metadata.get("quarter", "")
    year = metadata.get("fiscal_year", "")
    report_type = metadata.get("report_type", "")
    parts = [p for p in [bu, f"{quarter} {year}".strip(), report_type, metric] if p]
    return " - ".join(parts) if parts else doc_id


@mcp.tool()
def search_controlling_notes(
    query: str,
    fiscal_year: int | None = None,
    quarter: str | None = None,
    scenario: str | None = None,
    business_unit: str | None = None,
    top_k: int = 2,
) -> dict[str, Any]:
    """Query Financial Controlling notes using hybrid ChromaDB search and metadata filters.

    Note: `scenario` maps to `QuerySemanticFilter.report_type` (`Actual`, `Budget`, `Forecast`).
    Returns `status="refused_out_of_scope"` when filters are invalid or match zero documents.
    """
    capped_k = max(1, min(int(top_k), 5))
    applied_filter: dict[str, Any] = {}
    if fiscal_year is not None:
        applied_filter["fiscal_year"] = fiscal_year
    if quarter is not None:
        applied_filter["quarter"] = quarter
    if scenario is not None:
        applied_filter["scenario"] = scenario
    if business_unit is not None:
        applied_filter["business_unit"] = business_unit

    try:
        sem_filter = QuerySemanticFilter(
            fiscal_year=fiscal_year,
            quarter=quarter,
            report_type=scenario,
            business_unit=business_unit,
        )
    except ValidationError as exc:
        return {
            "status": "refused_out_of_scope",
            "applied_filter": applied_filter,
            "results": [],
            "message": f"Invalid metadata filter: {exc.errors()[0]['msg']}",
        }

    engine = get_engine()
    raw_results = engine.retrieve_semantic_hybrid(query, sem_filter, top_k=capped_k)
    if not raw_results:
        return {
            "status": "refused_out_of_scope",
            "applied_filter": applied_filter,
            "results": [],
            "message": (
                "No Controlling notes matched the requested metadata filter. "
                "Call list_supported_metadata_values to inspect valid values."
            ),
        }

    formatted = [
        {
            "doc_id": item["id"],
            "title": _format_title(item["metadata"], item["id"]),
            "content": item["doc"],
            "metadata": item["metadata"],
        }
        for item in raw_results
    ]
    return {
        "status": "ok",
        "applied_filter": applied_filter,
        "results": formatted,
        "message": f"Returned {len(formatted)} document(s) matching the semantic metadata filter.",
    }


@mcp.tool()
def list_supported_metadata_values() -> dict[str, list[Any]]:
    """Return distinct valid metadata values present in `data/controlling_notes.json`."""
    raw_notes: list[dict[str, Any]] = json.loads(DEFAULT_NOTES_PATH.read_text(encoding="utf-8"))
    return {
        "fiscal_years": sorted({int(n["fiscal_year"]) for n in raw_notes}),
        "quarters": sorted({str(n["quarter"]) for n in raw_notes}),
        "scenarios": sorted({str(n["report_type"]) for n in raw_notes}),
        "business_units": sorted({str(n["business_unit"]) for n in raw_notes}),
    }


@mcp.resource("controlling://schema/metadata")
def get_metadata_schema() -> str:
    """Expose the JSON schema of ControllingMetadata."""
    return json.dumps(ControllingMetadata.model_json_schema(), indent=2, ensure_ascii=False)


@mcp.resource("controlling://benchmark/summary")
def get_benchmark_summary() -> str:
    """Expose a static summary of the verified n=30 retrieval benchmark."""
    summary = {
        "dataset_size": 30,
        "in_scope_queries": 25,
        "out_of_scope_queries": 5,
        "chromadb_version": "1.5.9",
        "tokenizers_version": "0.20.3",
        "baseline_vector_only": {
            "recall_at_2": 0.96,
            "recall_at_2_label": "96.0% (24/25)",
            "refusal_rate": 0.0,
            "refusal_rate_label": "0.0% (0/5)",
        },
        "hybrid_semantic_filter": {
            "recall_at_2": 1.0,
            "recall_at_2_label": "100.0% (25/25)",
            "refusal_rate": 1.0,
            "refusal_rate_label": "100.0% (5/5)",
        },
        "note": (
            "Synthetic/curated Controlling notes corpus (15 docs). "
            "Uses ChromaDB only (no FAISS)."
        ),
    }
    return json.dumps(summary, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
