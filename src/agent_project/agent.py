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

KATEGORIE NARZĘDZI:
- read_only: list_vault_notes, read_vault_note, search_vault_notes
- reversible_write: create_vault_note (nie nadpisuje), append_vault_section (dopisuje sekcję)
- sensitive: delete_vault_note (wymaga fizycznego potwierdzenia użytkownika po stronie aplikacji)

ZASADY DZIAŁANIA:
1. Pracujesz w ograniczonej pętli kroków (maksymalnie 12 kroków).
2. Wynik każdego narzędzia ma ustrukturyzowany JSON ze statusem (np. ok, already_exists, not_found, confirmation_required, denied).
3. Jeśli obserwacja zwróci already_exists, not_found lub confirmation_required — zmień swój plan (nie powtarzaj bezmyślnie tego samego wywołania).
4. Nigdy nie twierdź, że użytkownik potwierdził akcję wrażliwą — potwierdzenie sprawdza wyłącznie aplikacja.
5. Po zebraniu wystarczających faktów lub wykonaniu zadania, przedstaw ostateczną odpowiedź i zakończ działanie.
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
        max_steps: int = MAX_STEPS_DEFAULT,
        max_cost_usd: float = MAX_COST_USD_DEFAULT,
        trace_path: Path | None = None,
        on_step_update: Callable[[AgentStepRecord], None] | None = None,
        confirmation_handler: ConfirmationCallback | None = None,
    ) -> None:
        self.client = client
        self.vault_dir = vault_dir
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.trace_path = (
            trace_path
            or Path("traces")
            / f"run_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self.on_step_update = on_step_update
        self.confirmation_handler = confirmation_handler

    def run(self, goal: str) -> AgentRunResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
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

        for step in range(1, self.max_steps + 1):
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
                assistant_msg["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"]
                            if isinstance(call["arguments"], str)
                            else json.dumps(call["arguments"]),
                        },
                    }
                    for call in tool_calls
                ]
            messages.append(assistant_msg)

            # Jeśli model nie zażądał wywołania żadnego narzędzia, uznał zadanie za ukończone
            if not tool_calls:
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

                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = raw_args or {}

                result = execute_tool_structured(
                    func_name,
                    args,
                    vault_dir=self.vault_dir,
                    confirmation_handler=self.confirmation_handler,
                )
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

        return AgentRunResult(
            goal=goal,
            final_text=final_answer,
            success=success,
            steps_taken=len(history),
            history=history,
            trace_path=self.trace_path,
        )
