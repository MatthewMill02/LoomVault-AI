"""Testy jednostkowe i regresyjne dla pętli agenta oraz narzędzi bazy wiedzy."""

import json
from io import BytesIO
from pathlib import Path

import pytest

from agent_project.agent import AgentRunner
from agent_project.llm import (
    MockClient,
    fetch_openrouter_models,
    get_configured_openrouter_model,
    get_openrouter_key_status,
)
from agent_project.tools import (
    _get_safe_vault_path,
    execute_tool,
    list_vault_notes,
    read_vault_note,
)
from agent_project.ui.autocomplete import (
    collect_vault_suggestions,
    current_word_bounds,
)
from agent_project.ui.rich_text import format_json_inline, render_rich_markdown
from agent_project.ui.trace_utils import list_trace_files, parse_trace_file


def test_list_vault_notes(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Notatka_A.md").write_text("# A", encoding="utf-8")
    (vault / "Notatka_B.md").write_text("# B", encoding="utf-8")
    (vault / "obrazek.png").write_bytes(b"data")

    notes = list_vault_notes(vault_dir=vault)
    assert notes == ["Notatka_A.md", "Notatka_B.md"]


def test_read_vault_note(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Wiedza.md").write_text("Przykładowa treść wiedzy", encoding="utf-8")

    content = read_vault_note("Wiedza.md", vault_dir=vault)
    assert content == "Przykładowa treść wiedzy"

    missing = read_vault_note("Brak.md", vault_dir=vault)
    assert "BŁĄD" in missing


def test_safe_vault_path_prevents_traversal(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()

    with pytest.raises(PermissionError):
        _get_safe_vault_path("../../../tajny_plik.txt", vault_dir=vault)


def test_execute_tool(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Notatka.md").write_text("Fakt naukowy", encoding="utf-8")

    list_res = execute_tool("list_vault_notes", {}, vault_dir=vault)
    assert "Notatka.md" in list_res

    read_res = execute_tool(
        "read_vault_note", {"filename": "Notatka.md"}, vault_dir=vault
    )
    assert read_res == "Fakt naukowy"

    err_res = execute_tool("nieznane_narzedzie", {})
    assert "BŁĄD" in err_res


def test_agent_runner_success(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "AI.md").write_text("Notatka o AI z linkiem [[Modele]]", encoding="utf-8")
    trace_file = tmp_path / "trace_success.jsonl"

    mock_client = MockClient(
        [
            {
                "text": "Muszę przeczytać notatkę o AI.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "read_vault_note",
                        "arguments": '{"filename": "AI.md"}',
                    }
                ],
            },
            {
                "text": "Przeczytałem notatkę. Rekomenduję połączenie [[AI]] z [[Modele]].",
                "tool_calls": [],
            },
        ]
    )

    runner = AgentRunner(client=mock_client, vault_dir=vault, trace_path=trace_file)
    result = runner.run("Sprawdź zawartość notatki AI.md")

    assert result.success is True
    assert result.steps_taken == 2
    assert "[[AI]]" in result.final_text
    assert trace_file.exists()

    # Weryfikacja zdarzeń w pliku śladu JSONL
    lines = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    events = [entry["event"] for entry in lines]
    assert "goal_started" in events
    assert "model_step" in events
    assert "tool_observation" in events
    assert "goal_completed" in events


def test_agent_runner_step_limit(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    trace_file = tmp_path / "trace_limit.jsonl"

    # Nieskończona pętla odpytywania o narzędzie
    infinite_tool_calls = [
        {
            "text": "Ciągle pytam o listę...",
            "tool_calls": [
                {"id": f"c_{i}", "name": "list_vault_notes", "arguments": "{}"}
            ],
        }
        for i in range(15)
    ]

    mock_client = MockClient(infinite_tool_calls)
    runner = AgentRunner(
        client=mock_client, vault_dir=vault, max_steps=3, trace_path=trace_file
    )
    result = runner.run("Wykonaj zadanie bez końca")

    assert result.success is False
    assert result.steps_taken == 3
    assert "Osiągnięto limit" in result.final_text


def test_openrouter_key_status_is_masked(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-key-1234567890abcdef")
    configured, preview = get_openrouter_key_status()
    assert configured is True
    assert "1234567890" not in preview
    assert "cdef" in preview


def test_get_configured_openrouter_model(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_NAME", "openrouter/free")
    assert get_configured_openrouter_model() == "openrouter/free"


def test_fetch_openrouter_models_filters(monkeypatch) -> None:
    sample_payload = {
        "data": [
            {
                "id": "paid/no-tools",
                "name": "Paid Model",
                "pricing": {"prompt": "0.001", "completion": "0.002"},
                "supported_parameters": ["temperature"],
            },
            {
                "id": "openrouter/free",
                "name": "Free Router",
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools"],
            },
            {
                "id": "google/gemma-3-27b-it:free",
                "name": "Gemma 3 Free",
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools"],
            },
        ]
    }

    class _FakeResp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(
        "agent_project.llm.urlopen",
        lambda req, timeout=10.0: _FakeResp(json.dumps(sample_payload).encode("utf-8")),
    )

    free_tools = fetch_openrouter_models(free_only=True, tools_only=True)
    ids = [m["id"] for m in free_tools]
    assert "openrouter/free" in ids
    assert "google/gemma-3-27b-it:free" in ids
    assert "paid/no-tools" not in ids


def test_parse_and_list_trace_files(tmp_path: Path) -> None:
    trace_file = tmp_path / "run_demo.jsonl"
    lines = [
        json.dumps({"event": "goal_started", "payload": {"goal": "Test goal"}}),
        json.dumps(
            {
                "event": "model_step",
                "payload": {
                    "step": 1,
                    "thought": "Checking",
                    "tool_calls": [],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                        "cost": 0.002,
                    },
                    "latency_ms": 150,
                },
            }
        ),
        "not-valid-json",
        json.dumps(
            {
                "event": "goal_completed",
                "payload": {"success": True, "steps_taken": 1, "final_text": "Done"},
            }
        ),
    ]
    trace_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    listed = list_trace_files(tmp_path)
    assert listed == [trace_file]

    summary = parse_trace_file(trace_file)
    assert summary.goal == "Test goal"
    assert summary.success is True
    assert summary.steps_taken == 1
    assert summary.total_tokens == 125
    assert summary.total_cost == pytest.approx(0.002)
    assert summary.total_latency_ms == 150
    assert summary.invalid_lines == 1
    assert summary.final_text == "Done"


def test_agent_runner_emits_live_phases(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Demo.md").write_text("# Demo", encoding="utf-8")
    phases: list[str] = []

    mock_client = MockClient(
        [
            {
                "text": "Sprawdzam listę.",
                "tool_calls": [
                    {"id": "p1", "name": "list_vault_notes", "arguments": "{}"}
                ],
            },
            {"text": "Gotowe.", "tool_calls": []},
        ]
    )
    runner = AgentRunner(
        client=mock_client,
        vault_dir=vault,
        trace_path=tmp_path / "phases.jsonl",
        on_phase_update=phases.append,
    )
    result = runner.run("Wylistuj")
    assert result.success is True
    assert any("wysyłanie zapytania do modelu" in p for p in phases)
    assert any("list_vault_notes" in p for p in phases)
    assert any("Finalizowanie" in p for p in phases)


def test_autocomplete_collects_vaults_and_word_bounds(tmp_path: Path) -> None:
    data = tmp_path / "data"
    vaults_root = data / "vaults"
    (vaults_root / "Podstawy_AI").mkdir(parents=True)
    (vaults_root / "Podstawy_AI" / "Architektura_Agentowa.md").write_text(
        "# A", encoding="utf-8"
    )
    (data / "inbox").mkdir(parents=True)
    (data / "images").mkdir(parents=True)

    suggestions = collect_vault_suggestions(data, vaults_root=vaults_root)
    assert "Podstawy_AI" in suggestions
    assert "Podstawy_AI/" in suggestions
    assert "Podstawy_AI/Architektura_Agentowa.md" in suggestions
    assert "Architektura_Agentowa.md" in suggestions
    assert "images" not in suggestions

    text = "Sprawdź Podstawy_AI w bazie"
    start, end = current_word_bounds(text, len("Sprawdź Pods"))
    assert text[start:end] == "Podstawy_AI"


def test_config_save_and_load(tmp_path: Path) -> None:
    from agent_project.config import LoomVaultConfig, load_config, save_config

    settings_file = tmp_path / ".loomvault_settings.json"
    default_cfg = load_config(settings_file)
    assert default_cfg.vaults_root == Path("data/vaults")

    custom_root = tmp_path / "obsidian_vaults"
    save_config(LoomVaultConfig(vaults_root=custom_root), settings_file)
    loaded = load_config(settings_file)
    assert loaded.vaults_root == custom_root


def test_recursive_vault_tools_and_folder_crud(tmp_path: Path) -> None:
    from agent_project.rag import load_and_chunk_vault, verify_citations
    from agent_project.tools import (
        create_vault_folder,
        create_vault_note,
        delete_vault_folder,
        list_vault_bases,
        list_vault_notes,
        read_vault_note,
        search_vault_notes,
    )

    # Path traversal blocked on folder CRUD
    blocked = create_vault_folder("../escape", vault_dir=tmp_path)
    assert blocked.status == "permission_denied"

    created = create_vault_folder("Nowa_Baza", vault_dir=tmp_path)
    assert created.status == "ok"
    assert list_vault_bases(tmp_path) == ["Nowa_Baza"]

    note_res = create_vault_note(
        "Nowa_Baza/Temat_1.md",
        "# Temat 1\n\nOpis algorytmu BFS.\n",
        vault_dir=tmp_path,
    )
    assert note_res.status == "ok"
    assert note_res.data["filename"] == "Nowa_Baza/Temat_1.md"

    assert list_vault_notes(tmp_path) == ["Nowa_Baza/Temat_1.md"]
    assert "BFS" in read_vault_note("Temat_1.md", vault_dir=tmp_path)
    matches = search_vault_notes("BFS", vault_dir=tmp_path)
    assert len(matches) == 1
    assert matches[0]["filename"] == "Nowa_Baza/Temat_1.md"

    chunks = load_and_chunk_vault(tmp_path)
    assert len(chunks) == 1
    assert chunks[0].source == "Nowa_Baza/Temat_1.md"

    check_rel = verify_citations(
        "Zobacz [source: Nowa_Baza/Temat_1.md]", {"Nowa_Baza/Temat_1.md"}
    )
    assert check_rel["all_valid"] is True
    check_bare = verify_citations(
        "Zobacz [source: Temat_1.md]", {"Nowa_Baza/Temat_1.md"}
    )
    assert check_bare["all_valid"] is True

    deleted = delete_vault_folder("Nowa_Baza", vault_dir=tmp_path)
    assert deleted.status == "ok"
    assert list_vault_bases(tmp_path) == []


def test_agent_runner_emits_active_paths(tmp_path: Path) -> None:
    vault = tmp_path / "vaults"
    (vault / "Docs").mkdir(parents=True)
    (vault / "Docs" / "Intro.md").write_text("# Intro\nHello", encoding="utf-8")

    emitted: list[tuple[set[str], set[str]]] = []
    mock_client = MockClient(
        [
            {
                "text": "Czytam Intro.md",
                "tool_calls": [
                    {
                        "id": "a1",
                        "name": "read_vault_note",
                        "arguments": '{"filename": "Docs/Intro.md"}',
                    }
                ],
            },
            {"text": "Gotowe.", "tool_calls": []},
        ]
    )
    runner = AgentRunner(
        client=mock_client,
        vault_dir=vault,
        trace_path=tmp_path / "paths.jsonl",
        on_active_paths=lambda a, f: emitted.append((a, f)),
    )
    result = runner.run("Przeczytaj Intro")
    assert result.success is True
    assert any("Docs/Intro.md" in a for a, _ in emitted)
    assert emitted[-1][0] == set()
    assert "Docs/Intro.md" in emitted[-1][1]


def test_clipboard_image_paste_saves_png_and_triggers_signal(
    tmp_path: Path, monkeypatch
) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtWidgets import QApplication

    from agent_project.ui import autocomplete

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(autocomplete, "DEFAULT_CLIPBOARD_DIR", tmp_path / "clip")

    img = QImage(32, 24, QImage.Format.Format_RGB32)
    img.fill(QColor("#7c5cff"))
    saved = autocomplete.save_clipboard_image(img)
    assert saved.exists()
    assert saved.suffix == ".png"
    assert saved.parent == (tmp_path / "clip").resolve()

    loaded = QImage(str(saved))
    assert not loaded.isNull()
    assert loaded.width() == 32 and loaded.height() == 24


def test_universal_router_picks_expected_mode() -> None:
    from agent_project.router import route_universal_request

    assert route_universal_request("Zrób notatkę ze screena", has_image=True) == "vlm"
    assert route_universal_request("Jak działa protokół MCP w tym projekcie?") == "rag"
    assert route_universal_request("Wyjaśnij czym jest FastEmbed") == "rag"
    assert (
        route_universal_request("Utwórz nową notatkę o sieciach neuronowych")
        == "create"
    )
    assert (
        route_universal_request("Wyjaśnij MCP i zapisz notatkę do LoomVault_Docs")
        == "create"
    )
    assert route_universal_request("Usuń starą notatkę z bazy") == "create"


def test_parse_gemma4_tool_calls_from_real_format() -> None:
    from agent_project.llm import parse_gemma4_tool_calls

    raw = (
        '<|tool_call>call:create_vault_note{content:<|"|># Interfejsy\n\n'
        '## Definicja\nInterfejs to kontrakt, który definiuje metody.<|"|>,'
        'filename:<|"|>Podstawy_AI/interfejsy.md<|"|>}<tool_call|>'
    )
    cleaned, calls = parse_gemma4_tool_calls(raw)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["name"] == "create_vault_note"
    args = json.loads(calls[0]["arguments"])
    assert args["filename"] == "Podstawy_AI/interfejsy.md"
    assert "kontrakt, który definiuje metody" in args["content"]


def test_inbox_tools_read_and_sandbox(tmp_path: Path) -> None:
    from agent_project.tools import execute_tool_structured

    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "intersejsy.txt").write_text("Treść o interfejsach", encoding="utf-8")

    listed = execute_tool_structured("list_inbox_notes", {}, inbox_dir=inbox)
    assert listed.status == "ok"
    assert listed.data["notes"] == ["intersejsy.txt"]

    read_res = execute_tool_structured(
        "read_inbox_note", {"filename": "intersejsy.txt"}, inbox_dir=inbox
    )
    assert read_res.status == "ok"
    assert "interfejsach" in read_res.message

    blocked = execute_tool_structured(
        "read_inbox_note", {"filename": "../.env"}, inbox_dir=inbox
    )
    assert blocked.status == "permission_denied"


def test_gemini_key_helpers_mask_and_save(tmp_path: Path, monkeypatch) -> None:
    from agent_project.llm import get_gemini_key_status, save_gemini_api_key

    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=fake-or-key-123456\n", encoding="utf-8")

    has_key, _ = get_gemini_key_status(env_file)
    assert has_key is False

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    save_gemini_api_key(
        "fake-gem-key-987654321",
        model="gemini-2.5-flash",
        env_path=env_file,
    )
    content = env_file.read_text(encoding="utf-8")
    assert "OPENROUTER_API_KEY=fake-or-key-123456" in content
    assert "GEMINI_API_KEY=fake-gem-key-987654321" in content
    assert "GEMINI_MODEL=gemini-2.5-flash" in content

    has_key, preview = get_gemini_key_status(env_file)
    assert has_key is True
    assert "4321" in preview
    assert "fake-gem-key-987654321" not in preview


def test_note_reference_highlighting_only_for_valid_notes() -> None:
    known = {
        "podstawy_ai/sieci_neuronowe.md",
        "sieci_neuronowe.md",
        "inbox/intersejsy.txt",
        "intersejsy.txt",
    }
    html_out = render_rich_markdown(
        "Sprawdź Podstawy_AI/Sieci_Neuronowe.md oraz intersejsy.txt i fake.md",
        known_notes=known,
    )
    assert "<b style='color:#5eb5ff;" in html_out
    assert "Podstawy_AI/Sieci_Neuronowe.md" in html_out
    assert "intersejsy.txt" in html_out
    # Nieistniejący plik nie powinien być pogrubiony ani pokolorowany jako referencja
    assert "&nbsp;fake.md&nbsp;" not in html_out


def test_file_extract_supports_txt_md_docx(tmp_path: Path) -> None:
    from docx import Document

    from agent_project.file_extract import (
        extract_document_text,
        is_document_file,
        is_image_file,
        is_supported_attachment,
    )

    txt = tmp_path / "wyklad.txt"
    txt.write_text("Notatka z wykładu TXT", encoding="utf-8")
    md = tmp_path / "notatka.md"
    md.write_text("# Tytuł MD", encoding="utf-8")
    docx_file = tmp_path / "opis.docx"
    doc = Document()
    doc.add_heading("Ewolucja architektury", level=2)
    table = doc.add_table(rows=2, cols=3)
    table.rows[0].cells[0].text = "Okres"
    table.rows[0].cells[1].text = "Era"
    table.rows[0].cells[2].text = "Opis"
    table.rows[1].cells[0].text = "2000-2010"
    table.rows[1].cells[1].text = "Era relacyjna"
    table.rows[1].cells[2].text = "RDBMS | SQL"
    doc.add_paragraph("Treść dokumentu DOCX")
    doc.save(str(docx_file))
    img = tmp_path / "slajd.png"
    img.write_bytes(b"png")

    assert is_document_file(txt) and is_supported_attachment(txt)
    assert is_document_file(md) and is_supported_attachment(md)
    assert is_document_file(docx_file) and is_supported_attachment(docx_file)
    assert is_image_file(img) and is_supported_attachment(img)

    assert "wykładu TXT" in extract_document_text(txt)
    assert "Tytuł MD" in extract_document_text(md)
    extracted_docx = extract_document_text(docx_file)
    assert "## Ewolucja architektury" in extracted_docx
    assert "| Okres | Era | Opis |" in extracted_docx
    assert "| --- | --- | --- |" in extracted_docx
    assert "| 2000-2010 | Era relacyjna | RDBMS \\| SQL |" in extracted_docx
    assert "Treść dokumentu DOCX" in extracted_docx
    assert (
        extracted_docx.index("## Ewolucja architektury")
        < extracted_docx.index("| Okres | Era | Opis |")
        < extracted_docx.index("Treść dokumentu DOCX")
    )


def test_rich_markdown_and_json_styling() -> None:
    md = (
        "# Nagłówek\n"
        "- Element z `kodem` oraz **pogrubieniem**\n"
        "- Link [[Architektura Agentowa]] i źródło [source: Protokol_MCP.md]\n"
        "- Ścieżka src/agent_project/agent.py i <script>alert(1)</script>"
    )
    rendered = render_rich_markdown(md)
    assert "#e8c27a" in rendered  # bursztynowy inline code
    assert "Cascadia Code" in rendered  # monospace
    assert "#5eb5ff" in rendered  # błękitny wikilink / ścieżka
    assert "#6ee7b7" in rendered  # szmaragdowa etykieta źródła
    assert "<script>" not in rendered  # bezpieczny HTML escape

    json_html = format_json_inline({"filename": "Protokol_MCP.md"})
    assert "#7dd3fc" in json_html  # klucz JSON
    assert "#e8c27a" in json_html  # wartość JSON


def test_agent_preserves_tool_call_extra_content(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    captured_messages: list[list[dict]] = []

    class RecordingClient:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, tools=None):
            captured_messages.append([dict(m) for m in messages])
            self.calls += 1
            if self.calls == 1:
                return {
                    "text": "",
                    "tool_calls": [
                        {
                            "id": "tc_1",
                            "name": "list_vault_notes",
                            "arguments": "{}",
                            "extra_content": {
                                "google": {"thought_signature": "sig-abc-123"}
                            },
                        }
                    ],
                }
            return {"text": "OK", "tool_calls": []}

    runner = AgentRunner(
        client=RecordingClient(),
        vault_dir=vault,
        trace_path=tmp_path / "sig.jsonl",
    )
    res = runner.run("List notes")
    assert res.success is True
    assert len(captured_messages) == 2
    assistant_msg = next(
        m for m in captured_messages[1] if m.get("role") == "assistant"
    )
    assert assistant_msg["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-abc-123"}
    }
