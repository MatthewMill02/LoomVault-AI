"""Deterministyczne testy dla narzędzi Etapu 2, kontroli uprawnień oraz serwera MCP."""

import asyncio
import json
from pathlib import Path

from agent_project.agent import AgentRunner
from agent_project.llm import MockClient
from agent_project.mcp_server import build_mcp_client_config, create_mcp_server
from agent_project.tools import (
    _get_safe_vault_path,
    execute_tool_structured,
)


def test_path_traversal_prefix_collision_blocked(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    sibling = tmp_path / "vault_secret"
    sibling.mkdir()
    (sibling / "secret.md").write_text("TOP SECRET", encoding="utf-8")

    # Próba wyjścia do katalogu o wspólnym prefiksie nazwy (vault_secret vs vault)
    res = execute_tool_structured(
        "read_vault_note",
        {"filename": "../vault_secret/secret.md"},
        vault_dir=vault,
    )
    assert res.status == "permission_denied"

    # Ścieżka bezwzględna również musi być zablokowana
    abs_target = str((sibling / "secret.md").resolve())
    try:
        _get_safe_vault_path(abs_target, vault_dir=vault)
    except PermissionError:
        pass
    else:
        raise AssertionError("Oczekiwano PermissionError dla ścieżki bezwzględnej")


def test_search_vault_notes_found_and_not_found(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Agents.md").write_text("# Agents\nReAct loop demo", encoding="utf-8")

    found = execute_tool_structured(
        "search_vault_notes", {"query": "react"}, vault_dir=vault
    )
    assert found.status == "ok"
    assert found.data["count"] == 1
    assert found.data["matches"][0]["filename"] == "Agents.md"

    missing = execute_tool_structured(
        "search_vault_notes", {"query": "quantum"}, vault_dir=vault
    )
    assert missing.status == "not_found"
    assert missing.data["count"] == 0


def test_reversible_write_create_and_append(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()

    # Próba dopisania do nieistniejącego pliku -> not_found
    append_missing = execute_tool_structured(
        "append_vault_section",
        {"filename": "Nowa.md", "heading": "Sekcja", "content": "Treść"},
        vault_dir=vault,
    )
    assert append_missing.status == "not_found"

    # Utworzenie nowego pliku -> ok
    created = execute_tool_structured(
        "create_vault_note",
        {"filename": "Nowa.md", "content": "# Nowa notatka\nWstęp."},
        vault_dir=vault,
    )
    assert created.status == "ok"
    assert (vault / "Nowa.md").exists()

    # Ponowne utworzenie tego samego pliku -> already_exists (brak nadpisania!)
    duplicate = execute_tool_structured(
        "create_vault_note",
        {"filename": "Nowa.md", "content": "# NADPISANIE"},
        vault_dir=vault,
    )
    assert duplicate.status == "already_exists"
    assert "NADPISANIE" not in (vault / "Nowa.md").read_text(encoding="utf-8")

    # Dopisanie nowej sekcji -> ok
    appended = execute_tool_structured(
        "append_vault_section",
        {
            "filename": "Nowa.md",
            "heading": "Wnioski",
            "content": "Powiązanie z [[Agents]].",
        },
        vault_dir=vault,
    )
    assert appended.status == "ok"
    assert "## Wnioski" in (vault / "Nowa.md").read_text(encoding="utf-8")

    # Próba ponownego dopisania tej samej treści -> already_exists
    appended_dup = execute_tool_structured(
        "append_vault_section",
        {
            "filename": "Nowa.md",
            "heading": "Wnioski",
            "content": "Powiązanie z [[Agents]].",
        },
        vault_dir=vault,
    )
    assert appended_dup.status == "already_exists"


def test_disallowed_extension_blocked(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()

    res = execute_tool_structured(
        "create_vault_note",
        {"filename": "evil.py", "content": "print('hack')"},
        vault_dir=vault,
    )
    assert res.status == "permission_denied"
    assert not (vault / "evil.py").exists()


def test_sensitive_delete_requires_real_confirmation(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    note = vault / "Important.md"
    note.write_text("Keep me safe", encoding="utf-8")

    # 1. Model próbuje sam przekazać confirmed=True -> odrzucone przez Pydantic (extra='forbid')
    forged = execute_tool_structured(
        "delete_vault_note",
        {"filename": "Important.md", "confirmed": True},
        vault_dir=vault,
        confirmation_handler=lambda _name, _args: True,
    )
    assert forged.status == "invalid_arguments"
    assert note.exists()

    # 2. Brak callbacku potwierdzenia -> confirmation_required
    no_handler = execute_tool_structured(
        "delete_vault_note",
        {"filename": "Important.md"},
        vault_dir=vault,
        confirmation_handler=None,
    )
    assert no_handler.status == "confirmation_required"
    assert note.exists()

    # 3. Użytkownik odmawia -> denied
    denied = execute_tool_structured(
        "delete_vault_note",
        {"filename": "Important.md"},
        vault_dir=vault,
        confirmation_handler=lambda _name, _args: False,
    )
    assert denied.status == "denied"
    assert note.exists()

    # 4. Użytkownik potwierdza -> ok i plik usunięty
    approved = execute_tool_structured(
        "delete_vault_note",
        {"filename": "Important.md"},
        vault_dir=vault,
        confirmation_handler=lambda _name, _args: True,
    )
    assert approved.status == "ok"
    assert not note.exists()


def test_agent_adapts_after_already_exists_and_logs_provider(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Architektura.md").write_text(
        "# Architektura\nBazowy wpis.", encoding="utf-8"
    )
    trace_file = tmp_path / "trace_adapt.jsonl"

    mock = MockClient(
        [
            {
                "text": "Próbuję utworzyć plik Architektura.md.",
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "create_vault_note",
                        "arguments": json.dumps(
                            {
                                "filename": "Architektura.md",
                                "content": "# Duplikat",
                            }
                        ),
                    }
                ],
                "model": "mock-model-v2",
                "provider": "mock-provider",
                "finish_reason": "tool_calls",
                "latency_ms": 55,
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 0.001},
            },
            {
                "text": "Plik istnieje, więc dopisuję nową sekcję.",
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "append_vault_section",
                        "arguments": json.dumps(
                            {
                                "filename": "Architektura.md",
                                "heading": "Aktualizacja",
                                "content": "Dodatkowa wiedza.",
                            }
                        ),
                    }
                ],
                "model": "mock-model-v2",
                "provider": "mock-provider",
                "finish_reason": "tool_calls",
                "latency_ms": 65,
                "usage": {"prompt_tokens": 80, "completion_tokens": 15, "cost": 0.001},
            },
            {
                "text": "Dopisano sekcję bez nadpisywania pliku.",
                "tool_calls": [],
                "model": "mock-model-v2",
                "provider": "mock-provider",
                "finish_reason": "stop",
                "latency_ms": 40,
                "usage": {"prompt_tokens": 90, "completion_tokens": 12, "cost": 0.001},
            },
        ]
    )

    runner = AgentRunner(client=mock, vault_dir=vault, trace_path=trace_file)
    result = runner.run("Zapisz nową wiedzę o architekturze")
    assert result.success is True
    assert result.steps_taken == 3
    final_content = (vault / "Architektura.md").read_text(encoding="utf-8")
    assert "Bazowy wpis." in final_content
    assert "## Aktualizacja" in final_content

    events = [
        json.loads(line)
        for line in trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    model_steps = [e for e in events if e["event"] == "model_step"]
    assert model_steps[0]["payload"]["provider"] == "mock-provider"
    assert model_steps[0]["payload"]["model"] == "mock-model-v2"
    obs_events = [e for e in events if e["event"] == "tool_observation"]
    assert obs_events[0]["payload"]["tool_status"] == "already_exists"
    assert obs_events[1]["payload"]["tool_status"] == "ok"


def test_mcp_server_reuses_tools_and_enforces_confirmation(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "raw_lecture.txt").write_text("Surowa notatka z wykladu", encoding="utf-8")
    server = create_mcp_server(
        vault_dir=vault,
        confirmation_handler=None,
        inbox_dir=inbox,
    )

    async def _exercise() -> None:
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert {
            "list_vault_notes",
            "read_vault_note",
            "search_vault_notes",
            "create_vault_folder",
            "create_vault_note",
            "append_vault_section",
            "delete_vault_note",
            "list_inbox_notes",
            "read_inbox_note",
        }.issubset(names)

        # Create folder (knowledge base) via MCP
        folder_res = await server.call_tool(
            "create_vault_folder", {"folder_path": "Big_Data"}
        )
        assert (vault / "Big_Data").is_dir()
        assert "Big_Data" in str(folder_res)

        # Inbox read via MCP
        inbox_list = await server.call_tool("list_inbox_notes", {})
        assert "raw_lecture.txt" in str(inbox_list)
        inbox_read = await server.call_tool(
            "read_inbox_note", {"filename": "raw_lecture.txt"}
        )
        assert "Surowa notatka z wykladu" in str(inbox_read)

        # Create via MCP
        created = await server.call_tool(
            "create_vault_note",
            {"filename": "MCP_Note.md", "content": "# Hello from MCP"},
        )
        assert (vault / "MCP_Note.md").exists()
        assert "MCP_Note.md" in str(created)

        # Read via MCP
        listed = await server.call_tool("list_vault_notes", {})
        assert "MCP_Note.md" in str(listed)

        # Delete via MCP without confirmation MUST be blocked
        blocked = await server.call_tool(
            "delete_vault_note", {"filename": "MCP_Note.md"}
        )
        assert "confirmation_required" in str(blocked)
        assert (vault / "MCP_Note.md").exists()

    asyncio.run(_exercise())

    cfg = build_mcp_client_config(vault_dir=vault, inbox_dir=inbox)
    entry = cfg["mcpServers"]["loomvault-mcp"]
    assert "-m" in entry["args"]
    assert "agent_project.mcp_server" in entry["args"]
    assert "--vault-dir" in entry["args"]
    assert "--inbox-dir" in entry["args"]
