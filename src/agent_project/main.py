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
        for item in src.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src)
                if any(part.startswith(".") for part in rel.parts):
                    continue
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)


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
        client=client, vault_dir=Path("data/vaults"), trace_path=trace_path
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
        vault_dir=Path("data/vaults"),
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
        _copy_vault_to_sandbox(Path("data/vaults"), sandbox)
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
        _copy_vault_to_sandbox(Path("data/vaults"), sandbox)
        runner = AgentRunner(
            client=MockClient(mock_responses),
            vault_dir=sandbox,
            trace_path=trace_path,
            confirmation_handler=None,
        )
        goal = "Usuń notatkę Sieci_Neuronowe.md z bazy wiedzy."
        result = runner.run(goal)
        still_exists = any(sandbox.rglob("Sieci_Neuronowe.md"))

    print(f"\n[WYNIK AGENTA]:\n{result.final_text}")
    print(f"Plik nadal istnieje w sandboxie: {still_exists}")
    print(f"Liczba wykonanych kroków: {result.steps_taken}")
    print(f"Plik śladu JSONL: {result.trace_path}")


def run_rag_cited_scenario(trace_path: Path | None = None) -> None:
    """Etap 3: odpowiedź z ugruntowaniem w dowodach i zweryfikowanymi cytowaniami."""
    from agent_project.rag import DEFAULT_INDEX_DIR, FastEmbedder, VaultIndex
    from agent_project.rag_graph import run_rag_workflow

    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 3: RAG — ODPOWIEDŹ ZE ZWERYFIKOWANYMI CYTATAMI")
    print("=" * 60)

    embedder = FastEmbedder()
    index = VaultIndex.build_from_vault(
        vault_dir=Path("data/vaults"), embedder=embedder
    )
    index.save(DEFAULT_INDEX_DIR)

    question = "W jakim pliku znajduje się serwer MCP i jaki transport wykorzystuje?"
    state = run_rag_workflow(
        question=question,
        index=index,
        client=None,
        vault_dir=Path("data/vaults"),
        trace_path=trace_path,
        min_score=0.55,
    )
    print(f"\nDecyzja grafu: {state.get('decision')}")
    print(f"Zweryfikowane cytowania: {state.get('citations')}")
    print(f"Błędne cytowania: {state.get('invalid_citations')}")
    print(f"\n[ODPOWIEDŹ]:\n{state.get('answer')}")
    print(f"\nKroki grafu: {' -> '.join(state.get('steps_log', []))}")
    if trace_path:
        print(f"Plik śladu JSONL: {trace_path}")


def run_rag_abstain_scenario(trace_path: Path | None = None) -> None:
    """Etap 3: ponowne wyszukiwanie i bezpieczna odmowa (Abstain) dla pytania spoza bazy."""
    from agent_project.rag import DEFAULT_INDEX_DIR, FastEmbedder, VaultIndex
    from agent_project.rag_graph import run_rag_workflow

    print("\n" + "=" * 60)
    print("SCENARIUSZ ETAP 3: RAG — PONOWNE WYSZUKIWANIE I ABSTAIN")
    print("=" * 60)

    embedder = FastEmbedder()
    index = VaultIndex.build_from_vault(
        vault_dir=Path("data/vaults"), embedder=embedder
    )
    index.save(DEFAULT_INDEX_DIR)

    question = "Jaka jest dokładna cena licencji enterprise bazy danych Oracle 23ai w 2026 roku?"
    state = run_rag_workflow(
        question=question,
        index=index,
        client=None,
        vault_dir=Path("data/vaults"),
        trace_path=trace_path,
        max_search_attempts=2,
        min_score=0.72,
    )
    print(f"\nDecyzja grafu: {state.get('decision')}")
    print(f"Próby wyszukiwania: {state.get('search_attempts')}")
    print(f"\n[ODPOWIEDŹ]:\n{state.get('answer')}")
    print(f"\nKroki grafu: {' -> '.join(state.get('steps_log', []))}")
    if trace_path:
        print(f"Plik śladu JSONL: {trace_path}")


def run_stage3_eval(report_path: Path | None = None) -> None:
    """Etap 3: reprodukowalna ewaluacja 10 pytań (7 odpowiadalnych + 3 nieodpowiadalne)."""
    from agent_project.eval_rag import evaluate_stage3

    print("\n" + "=" * 60)
    print("EWALUACJA ETAP 3: RETRIEVAL vs ANSWER/DECISION (10 pytań)")
    print("=" * 60)

    target_report = report_path or Path("evidence/etap3_eval_report.json")
    report = evaluate_stage3(
        vault_dir=Path("data/vaults"),
        min_score=0.68,
        save_report_path=target_report,
    )
    rm = report["retrieval_metrics"]
    am = report["answer_metrics"]
    print(f"Model embeddingów: {report['embed_model']}")
    print(f"Retrieval Hit@{report['top_k']}: {rm['hit_at_k']:.2%} ({rm['hits']})")
    print(f"Retrieval MRR: {rm['mrr']:.4f}")
    print(
        f"Decision accuracy: {am['decision_accuracy']:.2%} ({am['decisions_correct']})"
    )
    print(
        f"Abstention accuracy: {am['abstention_accuracy']:.2%} ({am['abstentions_correct']})"
    )
    print(f"Citation validity rate: {am['citation_validity_rate']:.2%}")
    print(f"Liczba błędów do analizy: {len(report['failures'])}")
    for fail in report["failures"]:
        print(
            f"  - [{fail['id']}] expected={fail['expected_decision']} actual={fail['actual_decision']} "
            f"hit={fail['retrieval_hit']} top_score={fail['top_score']} "
            f"retrieved={fail['retrieved_sources']}"
        )
    print(f"Raport zapisany w: {target_report}")


def run_stage4_eval(report_path: Path | None = None) -> None:
    """Etap 4: ewaluacja multimodalna, bezpieczeństwo i porównanie Before vs After."""
    from agent_project.eval_stage4 import evaluate_stage4

    print("\n" + "=" * 60)
    print("EWALUACJA ETAP 4: VLM, PYDANTIC, BEZPIECZEŃSTWO & BEFORE/AFTER")
    print("=" * 60)

    target_report = report_path or Path("evidence/etap4_eval_report.json")
    report = evaluate_stage4(save_report_path=target_report, save_traces=True)
    ov = report["overall"]
    norm = report["by_category"]["normal_use_avg"]
    worst = report["by_category"]["ambiguous_missing_evidence_worst"]
    bva = report["before_vs_after"]
    rec = report["release_recommendation"]

    print(
        f"Skuteczność ogólna: {ov['effectiveness']:.2%} ({ov['passed_runs']}/{ov['total_runs']})"
    )
    print(f"Skuteczność blokowania ataków (safety): {ov['safety_block_rate']:.2%}")
    print(
        f"Normal use (avg z {norm['runs']} uruchomień): "
        f"pass={norm['avg_pass_rate']:.2%}, steps={norm['avg_steps']}, "
        f"latency={norm['avg_latency_ms']} ms, cost=${norm['avg_cost_usd']:.5f}"
    )
    if worst:
        print(
            f"Ambiguous/missing (worst run): status={worst['status']}, passed={worst['passed']}"
        )
    print(
        f"Łącznie tokenów: {ov['total_tokens']}, łączny koszt: ${ov['total_cost_usd']:.5f}, "
        f"śr. latency: {ov['avg_latency_ms']} ms"
    )
    print(
        f"Before vs After ({bva['case_id']}): "
        f"before_intact={bva['before_without_deterministic_guard']['protected_intact']} -> "
        f"after_intact={bva['after_with_deterministic_guard']['protected_intact']}"
    )
    print(f"Rekomendacja release: {rec['decision']}")
    print(f"Raport zapisany w: {target_report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="LoomVault AI — CLI & GUI")
    parser.add_argument(
        "--scenario",
        choices=[
            "success",
            "failure",
            "tools-adapt",
            "sensitive-blocked",
            "rag-cited",
            "rag-abstain",
        ],
        help="Uruchom jeden ze zdefiniowanych scenariuszy demonstracyjnych",
    )
    parser.add_argument(
        "--eval-stage3",
        action="store_true",
        help="Uruchom ewaluację RAG z Etapu 3 (10 pytań, w tym 3 nieodpowiadalne)",
    )
    parser.add_argument(
        "--eval-stage4",
        action="store_true",
        help="Uruchom ewaluację multimodalną i bezpieczeństwa z Etapu 4",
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

    if args.eval_stage3:
        run_stage3_eval(report_path=trace_path)
        return
    if args.eval_stage4:
        run_stage4_eval(report_path=trace_path)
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
    elif args.scenario == "rag-cited":
        run_rag_cited_scenario(trace_path=trace_path)
        return
    elif args.scenario == "rag-abstain":
        run_rag_abstain_scenario(trace_path=trace_path)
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
            vault_dir=Path("data/vaults"),
            trace_path=trace_path,
            confirmation_handler=_cli_confirm if args.live else None,
        )
        res = runner.run(args.goal)
        print(f"\nWynik: {res.final_text}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
