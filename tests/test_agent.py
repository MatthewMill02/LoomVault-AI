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
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-1234567890abcdef")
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
