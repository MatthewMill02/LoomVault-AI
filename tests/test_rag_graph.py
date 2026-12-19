"""Rozdzielne testy Etapu 3: retrieval (chunking + indeks), cytowania oraz graf LangGraph."""

import re
from pathlib import Path

import numpy as np

from agent_project.llm import MockClient
from agent_project.rag import (
    VaultIndex,
    chunk_markdown,
    extract_citations,
    verify_citations,
)
from agent_project.rag_graph import run_rag_workflow


class FakeKeywordEmbedder:
    """Deterministyczny embedder offline do szybkich testów jednostkowych (zero sieci)."""

    def __init__(self, vocab: list[str] | None = None) -> None:
        self.model_name = "fake-keyword-embedder"
        self.vocab = vocab or [
            "mcp",
            "stdio",
            "path",
            "traversal",
            "sandbox",
            "delete",
            "fastembed",
            "cache",
            "rag",
            "citation",
            "eval",
            "react",
            "neural",
            "neuron",
            "security",
        ]

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            tokens = set(re.findall(r"[a-z0-9_]+", lower))
            vec = [1.0 if (v in tokens or v in lower) else 0.0 for v in self.vocab]
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


def _sample_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Protokol_MCP.md").write_text(
        "# Protokół MCP\n\n## Transport\nSerwer MCP używa transportu stdio.\n",
        encoding="utf-8",
    )
    (vault / "Bezpieczenstwo.md").write_text(
        "# Bezpieczeństwo\n\n## Sandbox\nBlokada Path Traversal oraz delete wymaga zgody.\n",
        encoding="utf-8",
    )
    (vault / "RAG.md").write_text(
        "# RAG\n\n## FastEmbed\nFastEmbed zapisuje cache w .cache/fastembed.\n",
        encoding="utf-8",
    )
    return vault


# ----------------------------------------------------------------------
# 1. Testy RETRIEVAL (niezależne od generowania odpowiedzi)
# ----------------------------------------------------------------------
def test_chunk_markdown_preserves_source_and_heading() -> None:
    content = "# Tytuł\nWstęp.\n\n## Sekcja A\nTreść sekcji A.\n\n## Sekcja B\n" + (
        "Długi akapit. " * 80
    )
    chunks = chunk_markdown("Demo.md", content, max_chars=250)
    assert len(chunks) >= 3
    assert all(c.source == "Demo.md" for c in chunks)
    headings = {c.heading for c in chunks}
    assert "Sekcja A" in headings
    assert "Sekcja B" in headings


def test_vault_index_build_save_load_and_search(tmp_path: Path) -> None:
    vault = _sample_vault(tmp_path)
    idx_dir = tmp_path / "index"
    embedder = FakeKeywordEmbedder()

    index = VaultIndex.build_from_vault(vault_dir=vault, embedder=embedder)
    saved_dir = index.save(idx_dir)
    assert (saved_dir / "chunks.json").exists()
    assert (saved_dir / "embeddings.npy").exists()

    loaded = VaultIndex.load(idx_dir, embedder=embedder)
    results = loaded.search("mcp stdio", top_k=2)
    assert results
    assert results[0].chunk.source == "Protokol_MCP.md"
    assert results[0].score > 0.5


# ----------------------------------------------------------------------
# 2. Testy WERYFIKACJI CYTATÓW
# ----------------------------------------------------------------------
def test_verify_citations_blocks_unretrieved_sources() -> None:
    text = (
        "MCP działa przez stdio [source: Protokol_MCP.md] oraz "
        "zobacz też [[Bezpieczenstwo]] i zmyślone [source: Halucynacja.md]."
    )
    extracted = extract_citations(text)
    assert "Protokol_MCP.md" in extracted
    assert "Bezpieczenstwo" in extracted
    assert "Halucynacja.md" in extracted

    report = verify_citations(text, {"Protokol_MCP.md", "Bezpieczenstwo.md"})
    assert report["all_valid"] is False
    assert report["invalid"] == ["Halucynacja.md"]
    assert len(report["valid"]) == 2


# ----------------------------------------------------------------------
# 3. Testy GRAF LANGGRAPH (wszystkie 5 decyzji przejścia)
# ----------------------------------------------------------------------
def test_rag_graph_cited_answer_and_hallucination_flag(tmp_path: Path) -> None:
    vault = _sample_vault(tmp_path)
    index = VaultIndex.build_from_vault(vault_dir=vault, embedder=FakeKeywordEmbedder())
    trace_file = tmp_path / "trace_answer.jsonl"

    client = MockClient(
        [
            {
                "text": "MCP używa stdio [source: Protokol_MCP.md].",
                "tool_calls": [],
                "model": "mock-rag",
                "provider": "mock",
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "cost": 0.0},
                "latency_ms": 20,
            }
        ]
    )

    state = run_rag_workflow(
        question="Jaki transport wykorzystuje MCP stdio?",
        index=index,
        client=client,
        vault_dir=vault,
        trace_path=trace_file,
        min_score=0.5,
    )
    assert state["decision"] == "answer"
    assert state["citations_valid"] is True
    assert "Protokol_MCP.md" in state["citations"]
    assert trace_file.exists()

    # Drugi przypadek: model halucynuje niepobrane źródło
    bad_client = MockClient(
        [
            {
                "text": "MCP używa stdio [source: Protokol_MCP.md] oraz [source: Zmyslony.md].",
                "tool_calls": [],
            }
        ]
    )
    bad_state = run_rag_workflow(
        question="Jaki transport wykorzystuje MCP stdio?",
        index=index,
        client=bad_client,
        vault_dir=vault,
        min_score=0.5,
    )
    assert bad_state["citations_valid"] is False
    assert "Zmyslony.md" in bad_state["invalid_citations"]
    assert "Ostrzeżenie weryfikatora cytowań" in bad_state["answer"]


def test_rag_graph_search_again_then_abstain(tmp_path: Path) -> None:
    vault = _sample_vault(tmp_path)
    index = VaultIndex.build_from_vault(vault_dir=vault, embedder=FakeKeywordEmbedder())

    state = run_rag_workflow(
        question="Jaka jest cena licencji Oracle 23ai w 2026 roku?",
        index=index,
        client=None,
        vault_dir=vault,
        max_search_attempts=2,
        min_score=0.5,
    )
    assert state["decision"] == "abstain"
    assert state["search_attempts"] == 2
    assert any("rewrite_query" in s for s in state["steps_log"])
    assert "ODMAWIAM ODPOWIEDZI" in state["answer"]


def test_rag_graph_ask_user_for_ambiguous_query(tmp_path: Path) -> None:
    vault = _sample_vault(tmp_path)
    index = VaultIndex.build_from_vault(vault_dir=vault, embedder=FakeKeywordEmbedder())

    state = run_rag_workflow(
        question="wyjaśnij to",
        index=index,
        vault_dir=vault,
    )
    assert state["decision"] == "ask_user"
    assert "Doprecyzuj" in state["answer"]


def test_rag_graph_use_tool_for_list_intent(tmp_path: Path) -> None:
    vault = _sample_vault(tmp_path)
    index = VaultIndex.build_from_vault(vault_dir=vault, embedder=FakeKeywordEmbedder())

    state = run_rag_workflow(
        question="Jakie notatki znajdują się w bazie?",
        index=index,
        vault_dir=vault,
    )
    assert state["used_tool"] is True
    assert state["decision"] == "answer"
    assert "Protokol_MCP.md" in state["answer"]
    assert state["citations_valid"] is True
