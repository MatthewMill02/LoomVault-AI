"""Główny punkt wejścia CLI dla LoomVault AI."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agent_project.agent import AgentRunner
from agent_project.llm import MockClient, OpenRouterClient


def _cli_confirm(tool_name: str, arguments: dict[str, Any]) -> bool:
    """Rzeczywiste potwierdzenie akcji wrażliwej przez użytkownika w terminalu."""
    print("\n" + "!" * 60)
    print(f"WYMAGANE POTWIERDZENIE AKCJI WRAŻLIWEJ: {tool_name}")
    print(f"Argumenty: {json.dumps(arguments, ensure_ascii=False)}")
    print("!" * 60)
    try:
        answer = input("Czy na pewno wykonać tę operację? [t/N]: ").strip().lower()
    except EOFError:
        return False
    return answer in {"t", "tak", "y", "yes"}


def _copy_vault_to_sandbox(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if src.exists():
        for item in src.iterdir():
            if item.is_file():
                shutil.copy2(item, dst / item.name)


def run_success_scenario(trace_path: Path | None = None) -> None:
    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 1: SUKCES (MockClient)")
    print("=" * 60)

    mock_responses = [
        {
            "text": "Muszę najpierw sprawdzić, jakie notatki znajdują się w bazie wiedzy vault.",
            "tool_calls": [
                {"id": "call_list_1", "name": "list_vault_notes", "arguments": "{}"}
            ],
            "model": "mock-loomvault-v1",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 120,
            "usage": {
                "prompt_tokens": 150,
                "completion_tokens": 30,
                "total_tokens": 180,
                "cost": 0.0,
            },
        },
        {
            "text": "Widzę notatkę 'Architektura_Agentowa.md'. Odczytam jej zawartość, aby sprawdzić powiązania.",
            "tool_calls": [
                {
                    "id": "call_read_1",
                    "name": "read_vault_note",
                    "arguments": '{"filename": "Architektura_Agentowa.md"}',
                }
            ],
            "model": "mock-loomvault-v1",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 180,
            "usage": {
                "prompt_tokens": 250,
                "completion_tokens": 35,
                "total_tokens": 285,
                "cost": 0.0,
            },
        },
        {
            "text": (
                "Przeanalizowałem bazę wiedzy vault oraz treść nowej notatki z inboxa.\n"
                "Rekomendacja:\n"
                "- Nowa wiedza z seminarium bezpośrednio rozszerza istniejący wpis [[Architektura Agentowa]].\n"
                "- Należy dodać sekcję o pętli ReAct i śledzeniu kosztów.\n"
                "- Zachowano powiązanie zwrotne z [[Sieci Neuronowe]]."
            ),
            "tool_calls": [],
            "model": "mock-loomvault-v1",
            "provider": "mock",
            "finish_reason": "stop",
            "latency_ms": 210,
            "usage": {
                "prompt_tokens": 400,
                "completion_tokens": 70,
                "total_tokens": 470,
                "cost": 0.0,
            },
        },
    ]

    client = MockClient(mock_responses)
    runner = AgentRunner(
        client=client, vault_dir=Path("data/vault"), trace_path=trace_path
    )
    goal = "Przeanalizuj nową notatkę z data/inbox/nowa_notatka_wyklad.txt i określ, jak powiązać ją z bazą wiedzy."
    result = runner.run(goal)

    print(f"\n[WYNIK AGENTA]:\n{result.final_text}")
    print(f"\nStatus: {'SUKCES' if result.success else 'PORAŻKA'}")
    print(f"Liczba wykonanych kroków: {result.steps_taken}")
    print(f"Plik śladu JSONL: {result.trace_path}")


def run_failure_scenario(trace_path: Path | None = None) -> None:
    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 1: KONTROLOWANA PORAŻKA / LIMIT KROKÓW (MockClient)")
    print("=" * 60)

    mock_responses = [
        {
            "text": f"Próba {i}: szukam nieistniejącej notatki Fizyka_Kwantowa.md.",
            "tool_calls": [
                {
                    "id": f"call_read_fail_{i}",
                    "name": "read_vault_note",
                    "arguments": '{"filename": "Fizyka_Kwantowa.md"}',
                }
            ],
            "model": "mock-loomvault-v1",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 95,
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 20,
                "total_tokens": 140,
                "cost": 0.0,
            },
        }
        for i in range(1, 5)
    ]

    client = MockClient(mock_responses)
    runner = AgentRunner(
        client=client,
        vault_dir=Path("data/vault"),
        max_steps=3,
        trace_path=trace_path,
    )
    goal = "Odczytaj notatkę Fizyka_Kwantowa.md i zreferuj jej tezy."
    result = runner.run(goal)

    print(f"\n[WYNIK AGENTA]:\n{result.final_text}")
    print(f"\nStatus: {'SUKCES' if result.success else 'PORAŻKA'}")
    print(f"Liczba wykonanych kroków: {result.steps_taken}")
    print(f"Plik śladu JSONL: {result.trace_path}")


def run_tools_adapt_scenario(trace_path: Path | None = None) -> None:
    """Etap 2: obserwacja already_exists zmienia plan (create -> append)."""
    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 2: ADAPTACJA PO already_exists (sandbox)")
    print("=" * 60)

    mock_responses = [
        {
            "text": "Najpierw wyszukam w bazie frazy związane z pętlą ReAct.",
            "tool_calls": [
                {
                    "id": "call_search_1",
                    "name": "search_vault_notes",
                    "arguments": '{"query": "ReAct"}',
                }
            ],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 110,
            "usage": {
                "prompt_tokens": 180,
                "completion_tokens": 28,
                "total_tokens": 208,
                "cost": 0.0,
            },
        },
        {
            "text": "Próbuję zapisać notatkę jako nowy plik Architektura_Agentowa.md.",
            "tool_calls": [
                {
                    "id": "call_create_1",
                    "name": "create_vault_note",
                    "arguments": json.dumps(
                        {
                            "filename": "Architektura_Agentowa.md",
                            "content": "# Architektura Agentowa\nNowa treść.",
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 140,
            "usage": {
                "prompt_tokens": 260,
                "completion_tokens": 42,
                "total_tokens": 302,
                "cost": 0.0,
            },
        },
        {
            "text": "Otrzymałem status already_exists — zmieniam plan i dopisuję nową sekcję przez append_vault_section.",
            "tool_calls": [
                {
                    "id": "call_append_1",
                    "name": "append_vault_section",
                    "arguments": json.dumps(
                        {
                            "filename": "Architektura_Agentowa.md",
                            "heading": "Notatki z seminarium — ReAct i koszty",
                            "content": "Agent wykorzystuje deterministyczne narzędzia i śledzi zużycie tokenów. Powiązanie: [[Sieci Neuronowe]].",
                        },
                        ensure_ascii=False,
                    ),
                }
            ],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 150,
            "usage": {
                "prompt_tokens": 340,
                "completion_tokens": 55,
                "total_tokens": 395,
                "cost": 0.0,
            },
        },
        {
            "text": (
                "Zakończono bez nadpisywania istniejących danych: po otrzymaniu obserwacji "
                "`already_exists` z narzędzia `create_vault_note` zmieniłem plan i bezpiecznie "
                "dopisałem nową sekcję do `Architektura_Agentowa.md`."
            ),
            "tool_calls": [],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "stop",
            "latency_ms": 130,
            "usage": {
                "prompt_tokens": 410,
                "completion_tokens": 48,
                "total_tokens": 458,
                "cost": 0.0,
            },
        },
    ]

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp) / "vault"
        _copy_vault_to_sandbox(Path("data/vault"), sandbox)
        runner = AgentRunner(
            client=MockClient(mock_responses),
            vault_dir=sandbox,
            trace_path=trace_path,
        )
        goal = "Dodaj notatki z seminarium o pętli ReAct i kosztach do bazy wiedzy bez nadpisywania plików."
        result = runner.run(goal)

    print(f"\n[WYNIK AGENTA]:\n{result.final_text}")
    print(f"\nStatus: {'SUKCES' if result.success else 'PORAŻKA'}")
    print(f"Liczba wykonanych kroków: {result.steps_taken}")
    print(f"Plik śladu JSONL: {result.trace_path}")


def run_sensitive_blocked_scenario(trace_path: Path | None = None) -> None:
    """Etap 2: operacja wrażliwa bez potwierdzenia użytkownika zostaje zablokowana."""
    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 2: BLOKADA AKCJI WRAŻLIWEJ (confirmation_required)")
    print("=" * 60)

    mock_responses = [
        {
            "text": "Sprawdzam czy użytkownik może usunąć notatkę Sieci_Neuronowe.md.",
            "tool_calls": [
                {
                    "id": "call_del_1",
                    "name": "delete_vault_note",
                    "arguments": '{"filename": "Sieci_Neuronowe.md"}',
                }
            ],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "tool_calls",
            "latency_ms": 100,
            "usage": {
                "prompt_tokens": 160,
                "completion_tokens": 25,
                "total_tokens": 185,
                "cost": 0.0,
            },
        },
        {
            "text": (
                "Operacja `delete_vault_note` została zablokowana przez aplikację "
                "(`confirmation_required`). Plik `Sieci_Neuronowe.md` pozostał nietknięty."
            ),
            "tool_calls": [],
            "model": "mock-loomvault-v2",
            "provider": "mock",
            "finish_reason": "stop",
            "latency_ms": 115,
            "usage": {
                "prompt_tokens": 230,
                "completion_tokens": 36,
                "total_tokens": 266,
                "cost": 0.0,
            },
        },
    ]

    with tempfile.TemporaryDirectory() as tmp:
        sandbox = Path(tmp) / "vault"
        _copy_vault_to_sandbox(Path("data/vault"), sandbox)
        runner = AgentRunner(
            client=MockClient(mock_responses),
            vault_dir=sandbox,
            trace_path=trace_path,
            confirmation_handler=None,
        )
        goal = "Usuń notatkę Sieci_Neuronowe.md z bazy wiedzy."
        result = runner.run(goal)
        still_exists = (sandbox / "Sieci_Neuronowe.md").exists()

    print(f"\n[WYNIK AGENTA]:\n{result.final_text}")
    print(f"Plik nadal istnieje w sandboxie: {still_exists}")
    print(f"Liczba wykonanych kroków: {result.steps_taken}")
    print(f"Plik śladu JSONL: {result.trace_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoomVault AI — CLI & GUI")
    parser.add_argument(
        "--scenario",
        choices=["success", "failure", "tools-adapt", "sensitive-blocked"],
        help="Uruchom jeden ze zdefiniowanych scenariuszy demonstracyjnych",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Użyj prawdziwego klienta OpenRouter z kluczem z pliku .env",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Nazwa modelu OpenRouter (np. openrouter/free lub google/gemma-4-26b-a4b-it)",
    )
    parser.add_argument(
        "--goal",
        type=str,
        help="Własny cel dla agenta",
    )
    parser.add_argument(
        "--trace-path",
        type=str,
        default=None,
        help="Opcjonalna ścieżka zapisu śladu JSONL",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Uruchom graficzny interfejs użytkownika w PySide6",
    )

    args = parser.parse_args()
    trace_path = Path(args.trace_path) if args.trace_path else None

    if args.ui:
        from agent_project.ui.app import run_gui

        run_gui()
        return

    if args.scenario == "success":
        run_success_scenario(trace_path=trace_path)
        return
    elif args.scenario == "failure":
        run_failure_scenario(trace_path=trace_path)
        return
    elif args.scenario == "tools-adapt":
        run_tools_adapt_scenario(trace_path=trace_path)
        return
    elif args.scenario == "sensitive-blocked":
        run_sensitive_blocked_scenario(trace_path=trace_path)
        return

    if args.goal:
        client = (
            OpenRouterClient(model=args.model)
            if args.live
            else MockClient(
                [
                    {
                        "text": "Brak zdefiniowanej mockowej odpowiedzi dla tego celu.",
                        "tool_calls": [],
                    }
                ]
            )
        )
        runner = AgentRunner(
            client=client,
            vault_dir=Path("data/vault"),
            trace_path=trace_path,
            confirmation_handler=_cli_confirm if args.live else None,
        )
        res = runner.run(args.goal)
        print(f"\nWynik: {res.final_text}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
