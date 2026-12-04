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
    total = len(questions)
    vector_hits = 0
    hybrid_hits = 0

    for q in questions:
        expected = q["expected_doc_id"]
        vec_res = engine.retrieve_vector_only(q["query"], top_k=2)
        if any(r["id"] == expected for r in vec_res):
            vector_hits += 1

        sem_filter = QuerySemanticFilter(**q["filter"])
        hyb_res = engine.retrieve_semantic_hybrid(q["query"], sem_filter, top_k=2)
        if any(r["id"] == expected for r in hyb_res):
            hybrid_hits += 1

    return {
        "total": total,
        "vector_only_recall_at_2": (vector_hits / total) * 100 if total else 0.0,
        "semantic_hybrid_recall_at_2": (hybrid_hits / total) * 100 if total else 0.0,
    }


if __name__ == "__main__":
    metrics = run_benchmark()
    print("| Estratégia | Recall@2 (%) |")
    print("| --- | --- |")
    print(f"| A. Busca Vetorial Pura | {metrics['vector_only_recall_at_2']:.1f}% |")
    print(f"| B. Busca Híbrida + Metadados Semânticos | {metrics['semantic_hybrid_recall_at_2']:.1f}% |")
