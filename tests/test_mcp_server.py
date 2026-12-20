import json

from src.mcp_server import (
    get_benchmark_summary,
    get_metadata_schema,
    list_supported_metadata_values,
    search_controlling_notes,
)


def test_list_supported_metadata_values_returns_expected_keys():
    values = list_supported_metadata_values()
    expected_keys = ("fiscal_years", "quarters", "scenarios", "business_units")
    for key in expected_keys:
        assert key in values
        assert isinstance(values[key], list) and len(values[key]) > 0
    assert 2025 in values["fiscal_years"]
    assert "Actual" in values["scenarios"]
    assert "Budget" in values["scenarios"]


def test_search_controlling_notes_in_scope():
    response = search_controlling_notes(
        query="What was the Actual Operating Margin for Mobility Solutions in Q3 2025?",
        fiscal_year=2025,
        quarter="Q3",
        scenario="Actual",
        business_unit="Mobility_Solutions",
        top_k=2,
    )
    assert response["status"] == "ok"
    assert len(response["results"]) >= 1
    assert response["results"][0]["doc_id"] == "MOB_2025_Q3_ACT_OM"
    assert "content" in response["results"][0]
    assert "metadata" in response["results"][0]
    assert "title" in response["results"][0]


def test_search_controlling_notes_out_of_scope_refuses():
    response = search_controlling_notes(
        query="What was the Actual Operating Margin for Mobility Solutions in Q3 2099?",
        fiscal_year=2099,
        quarter="Q3",
        scenario="Actual",
        business_unit="Mobility_Solutions",
        top_k=2,
    )
    assert response["status"] == "refused_out_of_scope"
    assert response["results"] == []
    assert response["message"]


def test_search_controlling_notes_invalid_filter_refuses():
    response = search_controlling_notes(
        query="Operating margin",
        scenario="NonExistentScenario",
    )
    assert response["status"] == "refused_out_of_scope"
    assert response["results"] == []


def test_mcp_resources_return_valid_json():
    schema = json.loads(get_metadata_schema())
    assert "properties" in schema
    assert "report_type" in schema["properties"]

    summary = json.loads(get_benchmark_summary())
    assert summary["dataset_size"] == 30
    assert summary["hybrid_semantic_filter"]["refusal_rate"] == 1.0
