"""Narzędzia do odczytu i podsumowywania plików śladu JSONL z katalogu traces/."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceSummary:
    path: Path
    goal: str = ""
    success: bool | None = None
    steps_taken: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost: float = 0.0
    total_latency_ms: int = 0
    final_text: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    invalid_lines: int = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens


def list_trace_files(traces_dir: Path) -> list[Path]:
    """Zwraca listę plików .jsonl posortowaną od najnowszych."""
    if not traces_dir.exists():
        return []
    files = [f for f in traces_dir.glob("*.jsonl") if f.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def parse_trace_file(path: Path) -> TraceSummary:
    """Bezpiecznie parsuje plik śladu JSONL i oblicza zagregowane metryki."""
    summary = TraceSummary(path=path)
    if not path.exists():
        return summary

    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            summary.invalid_lines += 1
            continue

        if not isinstance(entry, dict):
            summary.invalid_lines += 1
            continue

        summary.events.append(entry)
        event_type = entry.get("event")
        payload = entry.get("payload") or {}
        if not isinstance(payload, dict):
            continue

        if event_type == "goal_started":
            summary.goal = str(payload.get("goal") or "")
        elif event_type == "model_step":
            step_num = payload.get("step")
            if isinstance(step_num, int):
                summary.steps_taken = max(summary.steps_taken, step_num)
            usage = payload.get("usage") or {}
            if isinstance(usage, dict):
                summary.total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
                summary.total_completion_tokens += int(
                    usage.get("completion_tokens") or 0
                )
                summary.total_cost += float(usage.get("cost") or 0.0)
            summary.total_latency_ms += int(payload.get("latency_ms") or 0)
        elif event_type == "goal_completed":
            if "success" in payload:
                summary.success = bool(payload.get("success"))
            if isinstance(payload.get("steps_taken"), int):
                summary.steps_taken = payload["steps_taken"]
            summary.final_text = str(payload.get("final_text") or "")

    return summary
