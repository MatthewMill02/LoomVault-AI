"""Wątki robocze Qt (Agent / RAG / VLM) dla LoomVault AI."""

import tempfile
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from agent_project.agent import (
    MAX_STEPS_DEFAULT,
    AgentRunner,
    AgentRunResult,
    AgentStepRecord,
)
from agent_project.rag import DEFAULT_INDEX_DIR, FastEmbedder, VaultIndex
from agent_project.rag_graph import run_rag_workflow
from agent_project.ui.helpers import copy_vault_recursive
from agent_project.vision_agent import VisualRunResult, run_visual_agent_loop


class AgentWorker(QObject):
    """Wątek roboczy dla standardowej pętli agenta."""

    step_updated = Signal(AgentStepRecord)
    phase_updated = Signal(str)
    active_paths_updated = Signal(object, object)
    confirmation_requested = Signal(str, dict)
    finished = Signal(AgentRunResult)
    error_occurred = Signal(str)

    def __init__(self, runner: AgentRunner, goal: str) -> None:
        super().__init__()
        self.runner = runner
        self.goal = goal
        self._confirm_event = threading.Event()
        self._confirm_result = False
        self.runner.on_step_update = self._on_step
        self.runner.on_phase_update = self._on_phase
        self.runner.on_active_paths = self._on_paths
        self.runner.confirmation_handler = self._request_confirmation

    def _on_step(self, step_record: AgentStepRecord) -> None:
        self.step_updated.emit(step_record)

    def _on_phase(self, message: str) -> None:
        self.phase_updated.emit(message)

    def _on_paths(self, analyzing: set[str], final_sources: set[str]) -> None:
        self.active_paths_updated.emit(analyzing, final_sources)

    def _request_confirmation(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        self._confirm_result = False
        self._confirm_event.clear()
        self.phase_updated.emit(
            f"Oczekiwanie na potwierdzenie użytkownika: {tool_name}"
        )
        self.confirmation_requested.emit(tool_name, arguments)
        self._confirm_event.wait()
        return self._confirm_result

    def set_confirmation_decision(self, approved: bool) -> None:
        self._confirm_result = approved
        self._confirm_event.set()

    def run(self) -> None:
        try:
            result = self.runner.run(self.goal)
            self.finished.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


class RAGWorker(QObject):
    """Wątek roboczy dla hybrydowego grafu RAG (LangGraph + FastEmbed + SQLite)."""

    phase_updated = Signal(str)
    step_updated = Signal(str, int)
    active_paths_updated = Signal(object, object)
    finished = Signal(dict, object)
    error_occurred = Signal(str)

    def __init__(
        self,
        question: str,
        vault_dir: Path,
        cached_index: VaultIndex | None,
        client: Any | None,
        min_score: float = 0.52,
        trace_path: Path | None = None,
        base_filter: str | None = None,
        tag_filter: str | None = None,
    ) -> None:
        super().__init__()
        self.question = question
        self.vault_dir = vault_dir
        self.cached_index = cached_index
        self.client = client
        self.min_score = min_score
        self.trace_path = trace_path
        self.base_filter = base_filter
        self.tag_filter = tag_filter

    def run(self) -> None:
        try:
            index = self.cached_index
            if index is None:
                self.phase_updated.emit(
                    "RAG: aktualizacja przyrostowego indeksu SQLite..."
                )
                index, stats = VaultIndex.build_or_update(
                    vault_dir=self.vault_dir,
                    index_dir=DEFAULT_INDEX_DIR,
                    embedder=FastEmbedder(),
                )
                self.phase_updated.emit(
                    f"RAG: indeks gotowy (+{stats['added']} / ~{stats['updated']} / -{stats['deleted']})."
                )
            state = run_rag_workflow(
                question=self.question,
                index=index,
                client=self.client,
                vault_dir=self.vault_dir,
                trace_path=self.trace_path,
                top_k=3,
                min_score=self.min_score,
                base_filter=self.base_filter,
                tag_filter=self.tag_filter,
                on_phase_update=lambda m: self.phase_updated.emit(m),
                on_active_paths=lambda a, f: self.active_paths_updated.emit(a, f),
                on_step_update=lambda txt, n: self.step_updated.emit(txt, n),
            )
            self.finished.emit(dict(state), index)
        except Exception as e:
            self.error_occurred.emit(str(e))


class VisionWorker(QObject):
    """Wątek roboczy dla pętli multimodalnej VLM z barierami bezpieczeństwa."""

    phase_updated = Signal(str)
    step_updated = Signal(dict)
    active_paths_updated = Signal(object, object)
    finished = Signal(VisualRunResult)
    error_occurred = Signal(str)

    def __init__(
        self,
        goal: str,
        image_path: Path | None,
        client: Any,
        vault_dir: Path,
        use_sandbox: bool = False,
        max_steps: int = MAX_STEPS_DEFAULT,
        trace_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.goal = goal
        self.image_path = image_path
        self.client = client
        self.vault_dir = vault_dir
        self.use_sandbox = use_sandbox
        self.max_steps = max_steps
        self.trace_path = trace_path

    def run(self) -> None:
        try:
            if self.use_sandbox:
                with tempfile.TemporaryDirectory() as tmp:
                    sandbox = Path(tmp) / "vaults"
                    copy_vault_recursive(self.vault_dir, sandbox)
                    result = run_visual_agent_loop(
                        goal=self.goal,
                        image_path=self.image_path,
                        client=self.client,
                        vault_dir=sandbox,
                        max_steps=self.max_steps,
                        safety_enabled=True,
                        trace_path=self.trace_path,
                        on_phase_update=lambda m: self.phase_updated.emit(m),
                        on_active_paths=lambda a, f: self.active_paths_updated.emit(
                            a, f
                        ),
                        on_step_update=lambda p: self.step_updated.emit(p),
                    )
            else:
                result = run_visual_agent_loop(
                    goal=self.goal,
                    image_path=self.image_path,
                    client=self.client,
                    vault_dir=self.vault_dir,
                    max_steps=self.max_steps,
                    safety_enabled=True,
                    trace_path=self.trace_path,
                    on_phase_update=lambda m: self.phase_updated.emit(m),
                    on_active_paths=lambda a, f: self.active_paths_updated.emit(a, f),
                    on_step_update=lambda p: self.step_updated.emit(p),
                )
            self.finished.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))
