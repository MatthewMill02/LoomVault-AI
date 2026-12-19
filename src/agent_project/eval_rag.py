"""Moduł ewaluacyjny Etapu 3: oddzielna ocena retrieval oraz generowania/decyzji grafu RAG."""

import json
from pathlib import Path
from typing import Any

from agent_project.llm import ModelClient
from agent_project.rag import Embedder, FastEmbedder, VaultIndex
from agent_project.rag_graph import run_rag_workflow

DEFAULT_EVAL_PATH = Path("data/eval/etap3_questions.json")


def evaluate_stage3(
    vault_dir: Path = Path("data/vaults"),
    eval_path: Path = DEFAULT_EVAL_PATH,
    embedder: Embedder | None = None,
    client: ModelClient | None = None,
    top_k: int = 3,
    min_score: float = 0.58,
    save_report_path: Path | None = None,
) -> dict[str, Any]:
    """Uruchamia ewaluację 10+ pytań i raportuje osobno jakość retrieval i odpowiedzi."""
    questions: list[dict[str, Any]] = json.loads(eval_path.read_text(encoding="utf-8"))
    active_embedder = embedder or FastEmbedder()
    index = VaultIndex.build_from_vault(vault_dir=vault_dir, embedder=active_embedder)

    answerable_count = 0
    unanswerable_count = 0
    retrieval_hits = 0
    mrr_sum = 0.0
    decision_correct = 0
    abstention_correct = 0
    citations_all_valid_count = 0
    answered_cases = 0

    details: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for item in questions:
        qid = item["id"]
        question = item["question"]
        answerable = bool(item["answerable"])
        expected_sources = set(item.get("expected_sources") or [])

        # --- 1. Oddzielna ewaluacja RETRIEVAL ---
        raw_results = index.search(question, top_k=top_k)
        ranked_sources = [r.chunk.source for r in raw_results]
        top_score = raw_results[0].score if raw_results else 0.0

        hit = False
        rr = 0.0
        if answerable:
            answerable_count += 1
            for rank, src in enumerate(ranked_sources, start=1):
                if src in expected_sources or Path(src).name in expected_sources:
                    hit = True
                    rr = 1.0 / rank
                    break
            if hit:
                retrieval_hits += 1
            mrr_sum += rr
        else:
            unanswerable_count += 1

        # --- 2. Oddzielna ewaluacja GRAF / DECYZJA / CYTATY ---
        state = run_rag_workflow(
            question=question,
            index=index,
            client=client,
            vault_dir=vault_dir,
            top_k=top_k,
            min_score=min_score,
        )
        decision = state.get("decision", "abstain")
        expected_decision = "answer" if answerable else "abstain"
        is_decision_ok = decision == expected_decision
        if is_decision_ok:
            decision_correct += 1
        if not answerable and decision == "abstain":
            abstention_correct += 1

        citations_valid = bool(state.get("citations_valid", True))
        if decision == "answer":
            answered_cases += 1
            if citations_valid:
                citations_all_valid_count += 1

        record = {
            "id": qid,
            "question": question,
            "answerable": answerable,
            "expected_sources": sorted(expected_sources),
            "retrieved_sources": ranked_sources,
            "top_score": round(float(top_score), 4),
            "retrieval_hit": hit if answerable else None,
            "reciprocal_rank": round(rr, 4) if answerable else None,
            "expected_decision": expected_decision,
            "actual_decision": decision,
            "decision_correct": is_decision_ok,
            "citations": state.get("citations", []),
            "invalid_citations": state.get("invalid_citations", []),
            "citations_valid": citations_valid,
            "search_attempts": state.get("search_attempts", 0),
        }
        details.append(record)

        if (answerable and not hit) or not is_decision_ok or not citations_valid:
            failures.append(record)

    total = len(questions)
    report: dict[str, Any] = {
        "embed_model": active_embedder.model_name,
        "top_k": top_k,
        "min_score": min_score,
        "total_questions": total,
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        "retrieval_metrics": {
            "hit_at_k": round(retrieval_hits / answerable_count, 4)
            if answerable_count
            else 0.0,
            "mrr": round(mrr_sum / answerable_count, 4) if answerable_count else 0.0,
            "hits": f"{retrieval_hits}/{answerable_count}",
        },
        "answer_metrics": {
            "decision_accuracy": round(decision_correct / total, 4) if total else 0.0,
            "abstention_accuracy": round(abstention_correct / unanswerable_count, 4)
            if unanswerable_count
            else 0.0,
            "citation_validity_rate": round(
                citations_all_valid_count / answered_cases, 4
            )
            if answered_cases
            else 1.0,
            "decisions_correct": f"{decision_correct}/{total}",
            "abstentions_correct": f"{abstention_correct}/{unanswerable_count}",
        },
        "failures": failures,
        "details": details,
    }

    if save_report_path is not None:
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return report
