"""Testy jednostkowe nowych rozszerzeń LoomVault AI (konwertery, undo/diff, linki, SQLite RAG, pamięć)."""

import asyncio
from pathlib import Path

import numpy as np

from agent_project.agent import AgentRunner
from agent_project.file_extract import convert_file_to_markdown, extract_document_text
from agent_project.llm import MockClient
from agent_project.mcp_server import create_mcp_server
from agent_project.rag import VaultIndex
from agent_project.router import route_universal_request
from agent_project.tools import (
    TOOL_SPECS,
    execute_tool_structured,
)


class _SimpleEmbedder:
    model_name = "test-simple-embedder"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        vocab = ("mcp", "rag", "python", "sql", "oracle", "sieci", "bezpieczenstwo")
        rows = []
        for t in texts:
            low = t.lower()
            rows.append([1.0 if w in low else 0.0 for w in vocab])
        return np.asarray(rows, dtype=np.float32)


def test_csv_xlsx_pptx_and_docx_conversion(tmp_path: Path) -> None:
    # CSV z średnikiem
    csv_path = tmp_path / "dane.csv"
    csv_path.write_text("Nazwa;Wynik\nAlpha;10\nBeta;20\n", encoding="utf-8")
    csv_md = extract_document_text(csv_path)
    assert "| Nazwa | Wynik |" in csv_md
    assert "| Alpha | 10 |" in csv_md

    # XLSX (2 arkusze)
    from openpyxl import Workbook

    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Oceny"
    ws1.append(["Student", "Ocena"])
    ws1.append(["Anna", 5])
    ws2 = wb.create_sheet("Notatki")
    ws2.append(["Temat", "Status"])
    ws2.append(["RAG", "OK"])
    xlsx_path = tmp_path / "arkusz.xlsx"
    wb.save(xlsx_path)
    wb.close()
    xlsx_md = extract_document_text(xlsx_path)
    assert "## Arkusz: Oceny" in xlsx_md
    assert "## Arkusz: Notatki" in xlsx_md
    assert "| Anna | 5 |" in xlsx_md

    # PPTX (tytuł, punkt, tabela, notatki prelegenta)
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Wprowadzenie"
    slide.placeholders[1].text = "Pierwszy punkt"
    tbl = slide.shapes.add_table(2, 2, Inches(1), Inches(3), Inches(4), Inches(1)).table
    tbl.cell(0, 0).text = "Klucz"
    tbl.cell(0, 1).text = "Wartość"
    tbl.cell(1, 0).text = "A"
    tbl.cell(1, 1).text = "1"
    slide.notes_slide.notes_text_frame.text = "Przypomnienie o demo."
    pptx_path = tmp_path / "wyklad.pptx"
    prs.save(pptx_path)
    pptx_md = convert_file_to_markdown(pptx_path, tags=["wyklad"])
    assert "---" in pptx_md
    assert "  - wyklad" in pptx_md
    assert "## Slajd 1: Wprowadzenie" in pptx_md
    assert "- Pierwszy punkt" in pptx_md
    assert "| Klucz | Wartość |" in pptx_md
    assert "### Notatki prelegenta" in pptx_md
    assert "Przypomnienie o demo." in pptx_md

    # DOCX (brak ucinania powyżej 12k znaków)
    from docx import Document

    doc = Document()
    doc.add_heading("Długi dokument", level=1)
    long_para = "Testowa treść bez ucinania. " * 600
    doc.add_paragraph(long_para)
    docx_path = tmp_path / "dlugi.docx"
    doc.save(docx_path)
    docx_md = extract_document_text(docx_path)
    assert len(docx_md) > 15000
    assert "skrócona do" not in docx_md


def test_update_move_undo_history_and_convert_inbox(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    inbox = tmp_path / "inbox"
    vault.mkdir()
    inbox.mkdir()

    # 1. Konwersja CSV z inbox -> notatka .md z frontmatterem
    (inbox / "wyniki.csv").write_text("A,B\n1,2\n", encoding="utf-8")
    conv = execute_tool_structured(
        "convert_inbox_to_note",
        {
            "inbox_filename": "wyniki.csv",
            "target_filename": "Raporty/Wyniki.md",
            "tags": ["raport"],
        },
        vault_dir=vault,
        inbox_dir=inbox,
    )
    assert conv.status == "ok"
    note_path = vault / "Raporty" / "Wyniki.md"
    assert note_path.exists()
    assert "title:" in note_path.read_text(encoding="utf-8")

    # 2. Dopisanie sekcji i podmiana jej treści
    execute_tool_structured(
        "append_vault_section",
        {
            "filename": "Raporty/Wyniki.md",
            "heading": "Wnioski",
            "content": "Stara treść.",
        },
        vault_dir=vault,
    )
    upd = execute_tool_structured(
        "update_vault_section",
        {
            "filename": "Raporty/Wyniki.md",
            "heading": "Wnioski",
            "content": "Nowa treść.",
        },
        vault_dir=vault,
    )
    assert upd.status == "ok"
    assert "Nowa treść." in note_path.read_text(encoding="utf-8")
    assert "Stara treść." not in note_path.read_text(encoding="utf-8")
    assert "diff" in upd.data

    # 3. Przeniesienie notatki
    mv = execute_tool_structured(
        "move_vault_note",
        {
            "source": "Raporty/Wyniki.md",
            "destination": "Archiwum/Wyniki_v2.md",
        },
        vault_dir=vault,
    )
    assert mv.status == "ok"
    moved_path = vault / "Archiwum" / "Wyniki_v2.md"
    assert moved_path.exists()
    assert not note_path.exists()

    # 4. Historia i Undo (przeniesienie + aktualizacja sekcji)
    hist = execute_tool_structured("list_vault_history", {"limit": 5}, vault_dir=vault)
    assert hist.status == "ok"
    assert hist.data["count"] >= 4

    undo_mv = execute_tool_structured("undo_last_vault_change", {}, vault_dir=vault)
    assert undo_mv.status == "ok"
    assert note_path.exists()
    assert not moved_path.exists()

    undo_upd = execute_tool_structured("undo_last_vault_change", {}, vault_dir=vault)
    assert undo_upd.status == "ok"
    assert "Stara treść." in note_path.read_text(encoding="utf-8")


def test_analyze_vault_links_and_tags(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "BazaA").mkdir(parents=True)
    (vault / "BazaB").mkdir(parents=True)
    (vault / "BazaA" / "Alpha.md").write_text(
        "---\ntags: [ai, core]\n---\n# Alpha\nLink do [[Beta]] i [[NieIstnieje]].\n",
        encoding="utf-8",
    )
    (vault / "BazaB" / "Beta.md").write_text(
        "# Beta\nTreść z #python.\n",
        encoding="utf-8",
    )
    (vault / "BazaB" / "Orphan.md").write_text("# Orphan\nSamotna notatka.\n", encoding="utf-8")

    res = execute_tool_structured("analyze_vault_links", {}, vault_dir=vault)
    assert res.status == "ok"
    data = res.data
    assert data["total_notes"] == 3
    assert data["broken_links"] == [
        {"source": "BazaA/Alpha.md", "target": "NieIstnieje"}
    ]
    assert data["orphan_notes"] == ["BazaB/Orphan.md"]
    assert data["untagged_notes"] == ["BazaB/Orphan.md"]
    assert "ai" in data["tags"] and "python" in data["tags"]


def test_incremental_sqlite_index_and_filters(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    idx_dir = tmp_path / "idx"
    (vault / "Baza1").mkdir(parents=True)
    (vault / "Baza2").mkdir(parents=True)
    f1 = vault / "Baza1" / "MCP.md"
    f2 = vault / "Baza2" / "SQL.md"
    f1.write_text("---\ntags: [protokol]\n---\n# MCP\nProtokół mcp stdio.\n", encoding="utf-8")
    f2.write_text("---\ntags: [baza]\n---\n# SQL\nZapytania sql sqlite.\n", encoding="utf-8")

    embedder = _SimpleEmbedder()
    idx1, stats1 = VaultIndex.build_or_update(vault, idx_dir, embedder=embedder)
    assert stats1 == {"added": 2, "updated": 0, "deleted": 0, "unchanged": 0}
    assert len(embedder.calls) == 1

    # Drugie wywołanie bez zmian -> zero ponownych embeddingów
    idx2, stats2 = VaultIndex.build_or_update(vault, idx_dir, embedder=embedder)
    assert stats2 == {"added": 0, "updated": 0, "deleted": 0, "unchanged": 2}
    assert len(embedder.calls) == 1

    # Modyfikacja jednego pliku + usunięcie drugiego
    f1.write_text("---\ntags: [protokol]\n---\n# MCP\nProtokół mcp i python.\n", encoding="utf-8")
    f2.unlink()
    idx3, stats3 = VaultIndex.build_or_update(vault, idx_dir, embedder=embedder)
    assert stats3["updated"] == 1
    assert stats3["deleted"] == 1
    assert len(embedder.calls) == 2

    # Filtry po bazie i tagu
    hits = idx3.search("mcp python", top_k=3, base_filter="Baza1", tag_filter="protokol")
    assert hits and hits[0].chunk.source == "Baza1/MCP.md"
    assert hits[0].bm25_score > 0
    assert idx3.search("mcp", top_k=3, base_filter="Baza2") == []


def test_agent_multiturn_memory_and_inbox_dir(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    inbox = tmp_path / "inbox"
    vault.mkdir()
    inbox.mkdir()
    (inbox / "raw.txt").write_text("Tajny kod z wykładu: 42", encoding="utf-8")

    recorded_messages: list[list[dict]] = []

    class _SpyClient(MockClient):
        def complete(self, messages, tools=None):
            recorded_messages.append(list(messages))
            return super().complete(messages, tools)

    client = _SpyClient(
        [
            {
                "text": "Sprawdzam plik w inbox.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "read_inbox_note",
                        "arguments": '{"filename": "raw.txt"}',
                    }
                ],
            },
            {"text": "W pliku raw.txt jest kod 42.", "tool_calls": []},
            {"text": "Ten kod to 42.", "tool_calls": []},
        ]
    )
    runner = AgentRunner(
        client=client,
        vault_dir=vault,
        inbox_dir=inbox,
        trace_path=tmp_path / "trace.jsonl",
    )
    res1 = runner.run("Odczytaj raw.txt z inbox")
    assert "42" in res1.final_text
    assert len(runner.conversation_history) == 2

    res2 = runner.run("Jaki to był kod?")
    assert "42" in res2.final_text
    # Druga tura otrzymała kontekst poprzedniej rozmowy
    assert any(m.get("content") == "Odczytaj raw.txt z inbox" for m in recorded_messages[-1])


def test_mcp_exposes_all_tool_specs_and_router_keywords(tmp_path: Path) -> None:
    server = create_mcp_server(vault_dir=tmp_path, inbox_dir=tmp_path)

    async def _check() -> None:
        tools = await server.list_tools()
        assert {t.name for t in tools} == set(TOOL_SPECS.keys())

    asyncio.run(_check())
    assert route_universal_request("Przenieś notatkę A do folderu B") == "create"
    assert route_universal_request("Cofnij ostatnią zmianę") == "create"
    assert route_universal_request("Sprawdź martwe linki w bazie") == "create"
    assert route_universal_request("Konwertuj plik prezentacja.pptx do notatki") == "create"
