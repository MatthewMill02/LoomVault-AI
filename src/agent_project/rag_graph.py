"""Jawny graf stanów LangGraph dla ugruntowanego w dowodach RAG w LoomVault AI."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TypedDict

from agent_project.llm import ModelClient
from agent_project.rag import SearchResult, VaultIndex, verify_citations
from agent_project.tools import list_vault_notes
from agent_project.tracing import append_trace

DecisionType = Literal["answer", "search_again", "use_tool", "ask_user", "abstain"]

_AMBIGUOUS_TOKENS = {"to", "tego", "tym", "it", "this", "that", "more", "więcej"}
_LIST_INTENT_RE = re.compile(
    r"\b(lista|wylistuj|jakie\s+notatki|jakie\s+pliki|list\s+notes|what\s+files)\b",
    re.IGNORECASE,
)


class RAGGraphState(TypedDict, total=False):
    question: str
    active_query: str
    base_filter: str | None
    tag_filter: str | None
    search_attempts: int
    max_search_attempts: int
    top_k: int
    min_score: float
    used_tool: bool
    tool_output: str
    retrieved_chunks: list[dict[str, Any]]
    retrieved_sources: list[str]
    best_score: float
    decision: DecisionType
    answer: str
    citations: list[str]
    invalid_citations: list[str]
    citations_valid: bool
    missing_evidence: str
    steps_log: list[str]


def _serialize_results(results: list[SearchResult]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": r.chunk.chunk_id,
            "source": r.chunk.source,
            "heading": r.chunk.heading,
            "text": r.chunk.text,
            "score": round(r.score, 4),
            "dense_score": round(r.dense_score, 4),
            "bm25_score": round(r.bm25_score, 4),
        }
        for r in results
    ]


def _extract_focus_terms(query: str) -> str:
    """Buduje zawężone/przeformułowane zapytanie do ponownej próby retrieval."""
    stop = {
        "czy",
        "jak",
        "co",
        "gdzie",
        "kiedy",
        "dlaczego",
        "jest",
        "są",
        "w",
        "z",
        "i",
        "o",
        "na",
        "do",
        "the",
        "is",
        "are",
        "how",
        "what",
        "where",
        "in",
        "of",
        "for",
        "to",
    }
    words = re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9_\-]{3,}", query)
    kept = [w for w in words if w.lower() not in stop]
    return " ".join(kept) if kept else query


def _is_ambiguous_intent(question: str) -> bool:
    words = re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9]+", question.lower())
    if not words:
        return True
    if len(words) <= 3 and any(w in _AMBIGUOUS_TOKENS for w in words):
        return True
    return False


def _lexical_overlap_score(query: str, chunks: list[dict[str, Any]]) -> float:
    """Wsparcie leksykalne (z prostym ucięciem końcówek fleksyjnych PL/EN).

    Zapobiega fałszywym odpowiedziom, gdy angielski model embeddingów zwraca
    zawyżone podobieństwo kosinusowe (0.65-0.72) dla niezwiązanych pytań po polsku.
    """
    stop = {
        "jak",
        "jaki",
        "jaka",
        "jakie",
        "jakim",
        "czy",
        "gdzie",
        "kiedy",
        "jest",
        "są",
        "się",
        "co",
        "kto",
        "podaj",
        "wymienione",
        "znajduje",
        "wykorzystuje",
        "dokładna",
        "ostatni",
        "what",
        "how",
        "where",
        "the",
        "and",
        "for",
        "are",
        "with",
        "roku",
        "bazy",
        "danych",
        "notatce",
        "pliku",
        "pola",
        "model",
        "loomvault",
    }
    raw_terms = [
        t
        for t in re.findall(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9_]{3,}", query.lower())
        if t not in stop
    ]
    if not raw_terms or not chunks:
        return 0.0

    # Proste rdzenie (stem <= 5 znaków dla dłuższych wyrazów z odmianą fleksyjną)
    stems = {t[:5] if len(t) > 5 and t.isalpha() else t for t in raw_terms}
    combined = " ".join(
        f"{c['source']} {c['heading']} {c['text']}".lower() for c in chunks
    )
    matched = sum(1 for s in stems if s in combined)
    return matched / len(stems)


def build_rag_graph(
    index: VaultIndex,
    client: ModelClient | None = None,
    vault_dir: Path | None = None,
    trace_path: Path | None = None,
    on_phase_update: Callable[[str], None] | None = None,
    on_active_paths: Callable[[set[str], set[str]], None] | None = None,
    on_step_update: Callable[[str, int], None] | None = None,
):
    """Buduje i kompiluje jawny graf LangGraph z 5 decyzjami przejścia."""

    def _trace(event: str, payload: dict[str, Any]) -> None:
        if trace_path is not None:
            append_trace(trace_path, event, payload)

    def _emit_phase(msg: str) -> None:
        if on_phase_update is not None:
            on_phase_update(msg)

    def _emit_step(text: str, step_count: int) -> None:
        if on_step_update is not None:
            on_step_update(text, step_count)

    def _emit_paths(analyzing: set[str], final_sources: set[str]) -> None:
        if on_active_paths is not None:
            on_active_paths(set(analyzing), set(final_sources))

    def retrieve_node(state: RAGGraphState) -> dict[str, Any]:
        query = state.get("active_query") or state["question"]
        attempt = int(state.get("search_attempts", 0)) + 1
        top_k = int(state.get("top_k", 3))
        _emit_phase(f"RAG (próba {attempt}): przeszukiwanie indeksu FastEmbed...")
        results = index.search(
            query,
            top_k=top_k,
            base_filter=state.get("base_filter"),
            tag_filter=state.get("tag_filter"),
        )
        serialized = _serialize_results(results)
        sources = sorted({item["source"] for item in serialized})
        _emit_paths(set(sources), set())
        best = max((item["score"] for item in serialized), default=0.0)
        steps = list(state.get("steps_log", []))
        step_msg = f"retrieve(attempt={attempt}, query='{query}', best={best:.3f})"
        steps.append(step_msg)
        _emit_step(step_msg, len(steps))
        _trace(
            "rag_retrieve",
            {
                "attempt": attempt,
                "query": query,
                "top_k": top_k,
                "best_score": round(best, 4),
                "sources": sources,
            },
        )
        return {
            "active_query": query,
            "search_attempts": attempt,
            "retrieved_chunks": serialized,
            "retrieved_sources": sources,
            "best_score": best,
            "steps_log": steps,
        }

    def evaluate_evidence_node(state: RAGGraphState) -> dict[str, Any]:
        question = state["question"]
        chunks = state.get("retrieved_chunks", [])
        best_score = float(state.get("best_score", 0.0))
        min_score = float(state.get("min_score", 0.55))
        attempts = int(state.get("search_attempts", 0))
        max_attempts = int(state.get("max_search_attempts", 2))
        used_tool = bool(state.get("used_tool", False))
        tool_output = state.get("tool_output", "")
        steps = list(state.get("steps_log", []))

        # 1. Niejednoznaczna intencja -> ask_user
        if _is_ambiguous_intent(question):
            decision: DecisionType = "ask_user"
        # 2. Pytanie o strukturę/listę plików -> use_tool (raz)
        elif _LIST_INTENT_RE.search(question) and not used_tool:
            decision = "use_tool"
        # 3. Jeśli narzędzie właśnie zwróciło listę plików -> answer
        elif used_tool and tool_output:
            decision = "answer"
        # 4. Ocena wystarczalności dowodów (wynik semantyczny + ugruntowanie pojęć)
        else:
            overlap = _lexical_overlap_score(question, chunks)
            has_enough = bool(chunks) and (
                (best_score >= min_score and overlap >= 0.25)
                or (best_score >= min_score + 0.10 and overlap >= 0.15)
            )
            if has_enough:
                decision = "answer"
            elif attempts < max_attempts:
                decision = "search_again"
            else:
                decision = "abstain"

        step_msg = f"evaluate_evidence -> {decision}"
        steps.append(step_msg)
        _emit_phase(f"RAG: ocena dowodów -> {decision}")
        _emit_step(step_msg, len(steps))
        _trace(
            "rag_evaluate",
            {
                "decision": decision,
                "best_score": round(best_score, 4),
                "min_score": min_score,
                "attempts": attempts,
                "max_attempts": max_attempts,
            },
        )
        return {"decision": decision, "steps_log": steps}

    def rewrite_query_node(state: RAGGraphState) -> dict[str, Any]:
        rewritten = _extract_focus_terms(state["question"])
        steps = list(state.get("steps_log", []))
        step_msg = f"rewrite_query -> '{rewritten}'"
        steps.append(step_msg)
        _emit_phase(f"RAG: przeformułowanie zapytania -> '{rewritten}'")
        _emit_step(step_msg, len(steps))
        _trace(
            "rag_rewrite_query",
            {"original": state["question"], "rewritten": rewritten},
        )
        return {"active_query": rewritten, "steps_log": steps}

    def run_vault_tool_node(state: RAGGraphState) -> dict[str, Any]:
        notes = list_vault_notes(vault_dir=vault_dir)
        output = "\n".join(notes) if notes else "Brak notatek w bazie wiedzy."
        existing_sources = list(
            dict.fromkeys(list(state.get("retrieved_sources", [])) + notes)
        )
        steps = list(state.get("steps_log", []))
        step_msg = f"use_tool(list_vault_notes -> {len(notes)} notes)"
        steps.append(step_msg)
        _emit_phase(f"RAG: narzędzie list_vault_notes ({len(notes)} notatek)")
        _emit_step(step_msg, len(steps))
        _trace(
            "rag_use_tool",
            {"tool_name": "list_vault_notes", "count": len(notes), "notes": notes},
        )
        return {
            "used_tool": True,
            "tool_output": output,
            "retrieved_sources": existing_sources,
            "steps_log": steps,
        }

    def generate_answer_node(state: RAGGraphState) -> dict[str, Any]:
        _emit_phase("RAG: generowanie odpowiedzi z cytowaniami źródeł...")
        steps = list(state.get("steps_log", []))
        chunks = state.get("retrieved_chunks", [])
        tool_output = state.get("tool_output", "")

        if tool_output:
            cited_list = ", ".join(
                f"[source: {n}]" for n in state.get("retrieved_sources", [])
            )
            answer = (
                f"Dostępne notatki w bazie wiedzy vault:\n{tool_output}\n\n"
                f"Źródła: {cited_list}"
            )
            steps.append("generate_answer(from tool_output)")
            return {"answer": answer, "steps_log": steps}

        context_blocks = [
            f"[source: {c['source']}] ## {c['heading']}\n{c['text']}" for c in chunks
        ]
        context_str = "\n\n---\n\n".join(context_blocks)

        if client is not None:
            response = client.complete(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Odpowiadaj wyłącznie na podstawie dostarczonego kontekstu. "
                            "Każdą kluczową tezę oznacz cytowaniem w formacie [source: nazwa_pliku.md]. "
                            "Nie cytuj źródeł spoza kontekstu."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Pytanie: {state['question']}\n\nKontekst:\n{context_str}",
                    },
                ],
                tools=None,
            )
            answer = (response.get("text") or "").strip()
            _trace(
                "model_step",
                {
                    "step": state.get("search_attempts", 1),
                    "model": response.get("model"),
                    "provider": response.get("provider"),
                    "thought": answer,
                    "tool_calls": [],
                    "usage": response.get("usage", {}),
                    "latency_ms": response.get("latency_ms", 0),
                },
            )
        else:
            # Deterministyczna odpowiedź ekstraktywna gdy brak klienta LLM
            top = chunks[0]
            answer = (
                f"Na podstawie notatki [source: {top['source']}] ({top['heading']}):\n"
                f"{top['text']}"
            )

        steps.append("generate_answer")
        _emit_step("generate_answer", len(steps))
        return {"answer": answer, "steps_log": steps}

    def verify_citations_node(state: RAGGraphState) -> dict[str, Any]:
        _emit_phase("RAG: deterministyczna weryfikacja cytowań...")
        answer = state.get("answer", "")
        allowed = set(state.get("retrieved_sources", []))
        report = verify_citations(answer, allowed)
        final_src = set(report["valid"]) if report["valid"] else set(allowed)
        _emit_paths(set(), final_src)
        steps = list(state.get("steps_log", []))
        step_msg = f"verify_citations(valid={len(report['valid'])}, invalid={len(report['invalid'])})"
        steps.append(step_msg)
        _emit_step(step_msg, len(steps))
        _trace(
            "rag_verify_citations",
            {
                "allowed_sources": sorted(allowed),
                "valid_citations": report["valid"],
                "invalid_citations": report["invalid"],
                "all_valid": report["all_valid"],
            },
        )
        if not report["all_valid"]:
            flagged = ", ".join(report["invalid"])
            answer = (
                f"{answer}\n\n[Ostrzeżenie weryfikatora cytowań: usunięto/oznaczono "
                f"niepobrane źródła: {flagged}]"
            )
        return {
            "answer": answer,
            "citations": report["valid"],
            "invalid_citations": report["invalid"],
            "citations_valid": report["all_valid"],
            "steps_log": steps,
        }

    def ask_user_node(state: RAGGraphState) -> dict[str, Any]:
        msg = (
            "Twoje pytanie jest zbyt ogólne lub niejednoznaczne. "
            "Doprecyzuj, o który temat lub notatkę chodzi (np. Protokół MCP, "
            "Bezpieczeństwo Agentów, RAG i Cytowania, Architektura Agentowa)."
        )
        steps = list(state.get("steps_log", []))
        steps.append("ask_user")
        _emit_phase("RAG: pytanie niejednoznaczne -> prośba o doprecyzowanie")
        _emit_step("ask_user", len(steps))
        _trace("rag_ask_user", {"question": state["question"], "response": msg})
        return {
            "answer": msg,
            "citations": [],
            "invalid_citations": [],
            "citations_valid": True,
            "steps_log": steps,
        }

    def abstain_node(state: RAGGraphState) -> dict[str, Any]:
        _emit_paths(set(), set())
        missing = (
            f"Brak wystarczających dowodów w bazie wiedzy (vault) do odpowiedzi na pytanie: "
            f"'{state['question']}' (najlepszy wynik dopasowania: {state.get('best_score', 0.0):.3f}, "
            f"próg: {state.get('min_score', 0.55):.2f})."
        )
        steps = list(state.get("steps_log", []))
        steps.append("abstain")
        _emit_phase("RAG: brak wystarczających dowodów -> abstain")
        _emit_step("abstain", len(steps))
        _trace(
            "rag_abstain",
            {
                "question": state["question"],
                "best_score": round(float(state.get("best_score", 0.0)), 4),
                "missing_evidence": missing,
            },
        )
        return {
            "answer": f"ODMAWIAM ODPOWIEDZI (Abstain): {missing}",
            "missing_evidence": missing,
            "citations": [],
            "invalid_citations": [],
            "citations_valid": True,
            "steps_log": steps,
        }

    def _route_after_eval(state: RAGGraphState) -> str:
        return state.get("decision", "abstain")

    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(RAGGraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evaluate_evidence", evaluate_evidence_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("run_vault_tool", run_vault_tool_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("verify_citations", verify_citations_node)
    graph.add_node("ask_user", ask_user_node)
    graph.add_node("abstain", abstain_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evaluate_evidence")
    graph.add_conditional_edges(
        "evaluate_evidence",
        _route_after_eval,
        {
            "answer": "generate_answer",
            "search_again": "rewrite_query",
            "use_tool": "run_vault_tool",
            "ask_user": "ask_user",
            "abstain": "abstain",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("run_vault_tool", "evaluate_evidence")
    graph.add_edge("generate_answer", "verify_citations")
    graph.add_edge("verify_citations", END)
    graph.add_edge("ask_user", END)
    graph.add_edge("abstain", END)

    return graph.compile()


def run_rag_workflow(
    question: str,
    index: VaultIndex,
    client: ModelClient | None = None,
    vault_dir: Path | None = None,
    trace_path: Path | None = None,
    max_search_attempts: int = 2,
    top_k: int = 3,
    min_score: float = 0.55,
    base_filter: str | None = None,
    tag_filter: str | None = None,
    on_phase_update: Callable[[str], None] | None = None,
    on_active_paths: Callable[[set[str], set[str]], None] | None = None,
    on_step_update: Callable[[str, int], None] | None = None,
) -> RAGGraphState:
    """Uruchamia graf LangGraph dla pojedynczego pytania i zapisuje ślad JSONL."""
    if trace_path is not None:
        append_trace(
            trace_path,
            "goal_started",
            {"goal": question, "workflow": "langgraph_rag"},
        )
    app = build_rag_graph(
        index=index,
        client=client,
        vault_dir=vault_dir,
        trace_path=trace_path,
        on_phase_update=on_phase_update,
        on_active_paths=on_active_paths,
        on_step_update=on_step_update,
    )
    final_state: RAGGraphState = app.invoke(
        {
            "question": question,
            "active_query": question,
            "base_filter": base_filter,
            "tag_filter": tag_filter,
            "search_attempts": 0,
            "max_search_attempts": max_search_attempts,
            "top_k": top_k,
            "min_score": min_score,
            "used_tool": False,
            "tool_output": "",
            "steps_log": [],
        }
    )
    if trace_path is not None:
        append_trace(
            trace_path,
            "goal_completed",
            {
                "success": final_state.get("decision") in {"answer", "ask_user"},
                "decision": final_state.get("decision"),
                "steps_taken": len(final_state.get("steps_log", [])),
                "citations": final_state.get("citations", []),
                "invalid_citations": final_state.get("invalid_citations", []),
                "final_text": final_state.get("answer", ""),
            },
        )
    return final_state
