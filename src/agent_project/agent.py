"""Implementacja ograniczonej pętli agenta (Bounded Agent Loop) dla LoomVault AI."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_project.llm import ModelClient
from agent_project.tools import (
    TOOL_DEFINITIONS,
    ConfirmationCallback,
    execute_tool_structured,
)
from agent_project.tracing import append_trace

MAX_STEPS_DEFAULT = 12
MAX_COST_USD_DEFAULT = 0.10

SYSTEM_PROMPT = """Jesteś LoomVault AI — autonomicznym agentem zarządzającym bazą wiedzy Markdown dla Obsidian.
Twoim celem jest analiza bazy notatek, badanie relacji między informacjami i bezpieczne modyfikowanie bazy wiedzy.

STRUKTURA BAZY WIEDZY:
- baza wiedzy = FOLDER (podkatalog w katalogu baz, np. `Big_Data/`, `Podstawy_AI/`) — tworzy się go narzędziem `create_vault_folder`!
- notatka = PLIK `.md` wewnątrz folderu bazy (np. `Big_Data/Wstep.md`) — tworzy się go narzędziem `create_vault_note`.
- NIGDY nie twórz pliku `.md` zamiast folderu, gdy użytkownik prosi: "stwórz bazę wiedzy o nazwie X"! Najpierw wywołaj `create_vault_folder(folder_path="X")` (a ewentualne notatki zapisuj już wewnątrz tego folderu jako `X/Nazwa.md`).

KATEGORIE NARZĘDZI:
- read_only: list_vault_notes, read_vault_note, search_vault_notes, analyze_vault_links, list_vault_history, list_inbox_notes, read_inbox_note
- reversible_write: create_vault_folder, create_vault_note (nie nadpisuje), append_vault_section, update_vault_section (podmienia sekcję `##`), move_vault_note (przenosi/zmienia nazwę), convert_inbox_to_note (pełna konwersja pliku z inbox do .md z frontmatterem YAML), undo_last_vault_change
- sensitive: delete_vault_note (wymaga fizycznego potwierdzenia użytkownika po stronie aplikacji)

ZASADY DZIAŁANIA:
1. Pracujesz w ograniczonej pętli kroków (maksymalnie 12 kroków).
2. Jeśli użytkownik wskazuje plik z `inbox/` (`.txt`, `.md`, `.pdf`, `.docx`, `.csv`, `.xlsx`, `.pptx`), użyj `read_inbox_note` lub `convert_inbox_to_note` (dla pełnej konwersji bez ucinania) — nigdy nie zmyślaj treści pliku!
3. Wynik każdego narzędzia ma ustrukturyzowany JSON ze statusem (np. ok, already_exists, not_found, confirmation_required, denied).
4. Jeśli obserwacja zwróci already_exists, not_found lub confirmation_required — zmień swój plan (nie powtarzaj bezmyślnie tego samego wywołania).
5. Nigdy nie twierdź, że użytkownik potwierdził akcję wrażliwą — potwierdzenie sprawdza wyłącznie aplikacja.
6. Po zebraniu wystarczających faktów lub wykonaniu zadania, przedstaw ostateczną odpowiedź i zakończ działanie.
"""


@dataclass
class AgentStepRecord:
    step: int
    thought: str | None
    tool_calls: list[dict[str, Any]]
    observations: list[str]
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0


@dataclass
class AgentRunResult:
    goal: str
    final_text: str
    success: bool
    steps_taken: int
    history: list[AgentStepRecord] = field(default_factory=list)
    trace_path: Path | None = None


class AgentRunner:
    """Zarządza ograniczoną pętlą decyzyjną agenta."""

    def __init__(
        self,
        client: ModelClient,
        vault_dir: Path | None = None,
        inbox_dir: Path | None = None,
        max_steps: int = MAX_STEPS_DEFAULT,
        max_cost_usd: float = MAX_COST_USD_DEFAULT,
        trace_path: Path | None = None,
        on_step_update: Callable[[AgentStepRecord], None] | None = None,
        on_phase_update: Callable[[str], None] | None = None,
        on_active_paths: Callable[[set[str], set[str]], None] | None = None,
        confirmation_handler: ConfirmationCallback | None = None,
        conversation_history: list[dict[str, Any]] | None = None,
    ) -> None:
        self.client = client
        self.vault_dir = vault_dir
        self.inbox_dir = inbox_dir
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.trace_path = (
            trace_path
            or Path("traces")
            / f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self.on_step_update = on_step_update
        self.on_phase_update = on_phase_update
        self.on_active_paths = on_active_paths
        self.confirmation_handler = confirmation_handler
        self.conversation_history: list[dict[str, Any]] = list(
            conversation_history or []
        )

    def _emit_phase(self, message: str) -> None:
        if self.on_phase_update:
            self.on_phase_update(message)

    def _emit_paths(self, analyzing: set[str], final_sources: set[str]) -> None:
        if self.on_active_paths:
            self.on_active_paths(set(analyzing), set(final_sources))

    def run(
        self,
        goal: str,
        *,
        conversation_history: list[dict[str, Any]] | None = None,
    ) -> AgentRunResult:
        prior = (
            conversation_history
            if conversation_history is not None
            else self.conversation_history
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *prior,
            {"role": "user", "content": goal},
        ]

        # Log rozpoczęcia celu
        append_trace(
            self.trace_path,
            "goal_started",
            {"goal": goal, "max_steps": self.max_steps},
        )

        history: list[AgentStepRecord] = []
        final_answer = ""
        success = False
        total_cost = 0.0
        touched_paths: set[str] = set()
        analyzing_paths: set[str] = set()
        self._emit_paths(set(), set())

        for step in range(1, self.max_steps + 1):
            self._emit_phase(
                f"Krok {step}/{self.max_steps}: wysyłanie zapytania do modelu..."
            )
            response = self.client.complete(messages=messages, tools=TOOL_DEFINITIONS)

            content = response.get("text") or ""
            tool_calls = response.get("tool_calls") or []
            usage = response.get("usage", {})
            latency_ms = response.get("latency_ms", 0)
            if isinstance(usage, dict):
                total_cost += float(usage.get("cost") or 0.0)

            step_record = AgentStepRecord(
                step=step,
                thought=content if content else None,
                tool_calls=tool_calls,
                observations=[],
                usage=usage if isinstance(usage, dict) else {},
                latency_ms=int(latency_ms or 0),
            )

            # Rejestracja decyzji modelu w śladzie (pełna zgodność z Checkpoint 1: provider, model, tokens, cost, latency)
            append_trace(
                self.trace_path,
                "model_step",
                {
                    "step": step,
                    "model": response.get("model"),
                    "provider": response.get("provider"),
                    "retried_after": response.get("retried_after"),
                    "finish_reason": response.get("finish_reason"),
                    "thought": content,
                    "tool_calls": tool_calls,
                    "usage": usage,
                    "latency_ms": latency_ms,
                },
            )

            # Twardy limit kosztu (USD 0.10 na przebieg)
            if total_cost > self.max_cost_usd:
                final_answer = (
                    f"Zatrzymano: Przekroczono limit kosztu "
                    f"(${total_cost:.4f} > ${self.max_cost_usd:.2f})."
                )
                success = False
                if self.on_step_update:
                    self.on_step_update(step_record)
                history.append(step_record)
                break

            # Dodanie odpowiedzi modelu do kontekstu
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if content:
                assistant_msg["content"] = content
            if tool_calls:
                serialized_calls: list[dict[str, Any]] = []
                for call in tool_calls:
                    entry: dict[str, Any] = {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"]
                            if isinstance(call["arguments"], str)
                            else json.dumps(call["arguments"]),
                        },
                    }
                    if "extra_content" in call:
                        entry["extra_content"] = call["extra_content"]
                    serialized_calls.append(entry)
                assistant_msg["tool_calls"] = serialized_calls
            messages.append(assistant_msg)

            # Jeśli model nie zażądał wywołania żadnego narzędzia, uznał zadanie za ukończone
            if not tool_calls:
                self._emit_phase("Finalizowanie odpowiedzi i zapis śladu JSONL...")
                final_answer = content
                success = True
                if self.on_step_update:
                    self.on_step_update(step_record)
                history.append(step_record)
                break

            # Wykonanie narzędzi i zebranie obserwacji
            for call in tool_calls:
                call_id = call.get("id", "call_unknown")
                func_name = call.get("name", "")
                raw_args = call.get("arguments", {})
                self._emit_phase(
                    f"Krok {step}/{self.max_steps}: wykonywanie narzędzia '{func_name}'..."
                )

                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = raw_args or {}

                for key_name in ("filename", "source", "destination", "target_filename"):
                    val = args.get(key_name)
                    if isinstance(val, str) and val.strip():
                        analyzing_paths.add(val.strip())
                self._emit_paths(analyzing_paths, touched_paths)

                result = execute_tool_structured(
                    func_name,
                    args,
                    vault_dir=self.vault_dir,
                    confirmation_handler=self.confirmation_handler,
                    inbox_dir=self.inbox_dir,
                )
                if result.status == "ok":
                    for key_name in ("filename", "destination"):
                        data_fn = result.data.get(key_name)
                        if isinstance(data_fn, str) and data_fn.strip():
                            touched_paths.add(data_fn.strip())
                    data_folder = result.data.get("folder")
                    if isinstance(data_folder, str) and data_folder.strip():
                        touched_paths.add(data_folder.strip())
                    data_matches = result.data.get("matches")
                    if isinstance(data_matches, list):
                        for m in data_matches:
                            if isinstance(m, dict) and m.get("filename"):
                                touched_paths.add(str(m["filename"]))
                    data_notes = result.data.get("notes")
                    if isinstance(data_notes, list) and func_name == "list_vault_notes":
                        analyzing_paths.update(str(n) for n in data_notes if n)
                    self._emit_paths(analyzing_paths, touched_paths)
                observation = result.to_json()
                step_record.observations.append(
                    f"[{result.status} | {result.category}] {result.message}"
                )

                append_trace(
                    self.trace_path,
                    "tool_observation",
                    {
                        "step": step,
                        "tool_id": call_id,
                        "tool_name": func_name,
                        "tool_category": result.category,
                        "tool_status": result.status,
                        "arguments": args,
                        "observation": result.message,
                        "data": result.data,
                    },
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": observation,
                    }
                )

            if self.on_step_update:
                self.on_step_update(step_record)
            history.append(step_record)

        else:
            # Pętla zakończona przez wyczerpanie limitu kroków
            final_answer = f"Zatrzymano: Osiągnięto limit {self.max_steps} kroków bez finalizacji zadania."
            success = False

        append_trace(
            self.trace_path,
            "goal_completed",
            {
                "success": success,
                "steps_taken": len(history),
                "final_text": final_answer,
            },
        )

        # Zapisz zwartą turę konwersacji (bez nadmiaru surowych obserwacji narzędzi)
        if final_answer:
            self.conversation_history = [
                *prior,
                {"role": "user", "content": goal},
                {"role": "assistant", "content": final_answer},
            ][-20:]

        # Po zakończeniu zostawiamy podświetlone wyłącznie finalne źródła (emerald)
        final_sources = set(touched_paths)
        self._emit_paths(set(), final_sources)

        return AgentRunResult(
            goal=goal,
            final_text=final_answer,
            success=success,
            steps_taken=len(history),
            history=history,
            trace_path=self.trace_path,
        )
