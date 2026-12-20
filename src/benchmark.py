import json
from pathlib import Path
from typing import Dict, List

from src.indexer import load_and_index_notes
from src.retrievers import ControllingRetrievalEngine
from src.schemas import QuerySemanticFilter


def run_benchmark(
    notes_path: Path = Path("data/controlling_notes.json"),
    questions_path: Path = Path("data/benchmark_questions.json"),
) -> Dict[str, float]:
    """Executa o benchmark A/B comparando busca vetorial pura vs. híbrida semântica."""
    engine = ControllingRetrievalEngine()
    load_and_index_notes(notes_path, engine)

    questions: List[dict] = json.loads(questions_path.read_text(encoding="utf-8"))
    in_scope = [q for q in questions if q["expected_doc_id"] is not None]
    out_of_scope = [q for q in questions if q["expected_doc_id"] is None]

    vector_hits = 0
    hybrid_hits = 0
    for q in in_scope:
        expected = q["expected_doc_id"]
        vec_res = engine.retrieve_vector_only(q["query"], top_k=2)
        if any(r["id"] == expected for r in vec_res):
            vector_hits += 1

        sem_filter = QuerySemanticFilter(**q["filter"])
        hyb_res = engine.retrieve_semantic_hybrid(q["query"], sem_filter, top_k=2)
        if any(r["id"] == expected for r in hyb_res):
            hybrid_hits += 1

    vector_refusals = 0
    hybrid_refusals = 0
    for q in out_of_scope:
        vec_res = engine.retrieve_vector_only(q["query"], top_k=2)
        if len(vec_res) == 0:
            vector_refusals += 1

        sem_filter = QuerySemanticFilter(**q["filter"])
        hyb_res = engine.retrieve_semantic_hybrid(q["query"], sem_filter, top_k=2)
        if len(hyb_res) == 0:
            hybrid_refusals += 1

    n_in = len(in_scope)
    n_out = len(out_of_scope)
    return {
        "total": len(questions),
        "in_scope_total": n_in,
        "out_of_scope_total": n_out,
        "vector_only_recall_at_2": (vector_hits / n_in) * 100 if n_in else 0.0,
        "semantic_hybrid_recall_at_2": (hybrid_hits / n_in) * 100 if n_in else 0.0,
        "vector_only_refusal_rate": (vector_refusals / n_out) * 100 if n_out else 0.0,
        "semantic_hybrid_refusal_rate": (hybrid_refusals / n_out) * 100 if n_out else 0.0,
    }


if __name__ == "__main__":
    metrics = run_benchmark()
    print(f"Total: {metrics['total']} ({metrics['in_scope_total']} in-scope, {metrics['out_of_scope_total']} out-of-scope)")
    print("| Estratégia | Recall@2 In-Scope (%) | Refusal Rate Out-of-Scope (%) |")
    print("| --- | --- | --- |")
    print(
        f"| A. Busca Vetorial Pura | {metrics['vector_only_recall_at_2']:.1f}% | {metrics['vector_only_refusal_rate']:.1f}% |"
    )
    print(
        f"| B. Busca Híbrida + Metadados Semânticos | {metrics['semantic_hybrid_recall_at_2']:.1f}% | {metrics['semantic_hybrid_refusal_rate']:.1f}% |"
    )
