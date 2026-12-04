from pathlib import Path
import chromadb

from src.indexer import load_and_index_notes
from src.retrievers import ControllingRetrievalEngine
from src.schemas import QuerySemanticFilter


def test_semantic_hybrid_isolates_fiscal_year_and_report_type() -> None:
    client = chromadb.Client()
    engine = ControllingRetrievalEngine(collection_name="test_controlling_docs", client=client)
    load_and_index_notes(Path("data/controlling_notes.json"), engine)

    semantic_filter = QuerySemanticFilter(
        fiscal_year=2025,
        quarter="Q3",
        business_unit="Mobility_Solutions",
        report_type="Actual",
    )
    results = engine.retrieve_semantic_hybrid(
        query="What was the Operating Margin for Mobility Solutions in Q3?",
        semantic_filter=semantic_filter,
        top_k=2,
    )

    assert len(results) >= 1
    assert results[0]["id"] == "MOB_2025_Q3_ACT_OM"
    assert results[0]["metadata"]["fiscal_year"] == 2025
    assert results[0]["metadata"]["report_type"] == "Actual"


def test_semantic_hybrid_isolates_budget_from_actual() -> None:
    client = chromadb.Client()
    engine = ControllingRetrievalEngine(collection_name="test_controlling_budget", client=client)
    load_and_index_notes(Path("data/controlling_notes.json"), engine)

    semantic_filter = QuerySemanticFilter(
        fiscal_year=2025,
        quarter="Q3",
        business_unit="Mobility_Solutions",
        report_type="Budget",
    )
    results = engine.retrieve_semantic_hybrid(
        query="What was the Operating Margin for Mobility Solutions in Q3?",
        semantic_filter=semantic_filter,
        top_k=2,
    )

    assert len(results) >= 1
    assert results[0]["metadata"]["fiscal_year"] == 2025
    assert results[0]["metadata"]["report_type"] == "Budget"


def test_semantic_hybrid_isolates_business_unit_and_forecast() -> None:
    client = chromadb.Client()
    engine = ControllingRetrievalEngine(collection_name="test_controlling_forecast", client=client)
    load_and_index_notes(Path("data/controlling_notes.json"), engine)

    semantic_filter = QuerySemanticFilter(
        fiscal_year=2026,
        quarter="Q1",
        business_unit="Industrial_Tech",
        report_type="Forecast",
    )
    results = engine.retrieve_semantic_hybrid(
        query="What is the Industrial Tech Q1 outlook?",
        semantic_filter=semantic_filter,
        top_k=2,
    )

    assert len(results) >= 1
    assert results[0]["metadata"]["fiscal_year"] == 2026
    assert results[0]["metadata"]["business_unit"] == "Industrial_Tech"
    assert results[0]["metadata"]["report_type"] == "Forecast"
