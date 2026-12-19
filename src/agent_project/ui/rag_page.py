"""Widok PySide6 dla Etapu 3: RAG (FastEmbed) + graf stanów LangGraph + weryfikacja cytowań."""

import html
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_project.rag import DEFAULT_INDEX_DIR, FastEmbedder, VaultIndex
from agent_project.rag_graph import run_rag_workflow
from agent_project.ui.icon_utils import icon_size, svg_icon
from agent_project.ui.rich_text import apply_rich_document_css, render_rich_markdown


def _pill(fg: str, bg: str, border: str) -> str:
    return (
        f"color: {fg}; background-color: {bg}; border: 1px solid {border};"
        "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
    )


class RAGWorker(QObject):
    """Wykonuje wyszukiwanie FastEmbed + graf LangGraph w tle."""

    finished = Signal(dict, str)  # final_state, trace_path_str
    error_occurred = Signal(str)

    def __init__(
        self,
        question: str,
        vault_dir: Path,
        cached_index: VaultIndex | None,
        min_score: float,
        trace_path: Path,
        on_index_ready,
    ) -> None:
        super().__init__()
        self.question = question
        self.vault_dir = vault_dir
        self.cached_index = cached_index
        self.min_score = min_score
        self.trace_path = trace_path
        self.on_index_ready = on_index_ready

    def run(self) -> None:
        try:
            index = self.cached_index
            if index is None:
                embedder = FastEmbedder()
                index = VaultIndex.build_from_vault(
                    vault_dir=self.vault_dir, embedder=embedder
                )
                index.save(DEFAULT_INDEX_DIR)
                self.on_index_ready(index)

            state = run_rag_workflow(
                question=self.question,
                index=index,
                client=None,
                vault_dir=self.vault_dir,
                trace_path=self.trace_path,
                max_search_attempts=2,
                top_k=3,
                min_score=self.min_score,
            )
            self.finished.emit(dict(state), str(self.trace_path))
        except Exception as err:
            self.error_occurred.emit(str(err))


class RAGPage(QWidget):
    """Zakładka do interaktywnego testowania grafu RAG LangGraph i cytowań."""

    trace_saved = Signal(Path)

    def __init__(self, vault_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.vault_dir = vault_dir
        self._cached_index: VaultIndex | None = None
        self._worker_thread: QThread | None = None
        self._worker: RAGWorker | None = None
        self._last_trace: Path | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Górna karta pytania
        query_card = QFrame()
        query_card.setProperty("class", "card")
        q_layout = QVBoxLayout(query_card)
        q_layout.setContentsMargins(14, 14, 14, 14)
        q_layout.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel(
            "Zapytanie do grafu LangGraph RAG (FastEmbed + .cache/fastembed)"
        )
        title.setProperty("class", "sectionTitle")
        header.addWidget(title)
        header.addStretch()

        header.addWidget(QLabel("Próg dopasowania:"))
        self.min_score_spin = QDoubleSpinBox()
        self.min_score_spin.setRange(0.10, 0.99)
        self.min_score_spin.setSingleStep(0.05)
        self.min_score_spin.setValue(0.68)
        self.min_score_spin.setFixedWidth(74)
        header.addWidget(self.min_score_spin)

        self.rebuild_btn = QPushButton("Przebuduj indeks")
        self.rebuild_btn.setIcon(svg_icon("refresh-cw", "#dbe0ee", 14))
        self.rebuild_btn.setIconSize(icon_size(14))
        self.rebuild_btn.setProperty("class", "secondary")
        self.rebuild_btn.clicked.connect(self._invalidate_index)
        header.addWidget(self.rebuild_btn)
        q_layout.addLayout(header)

        input_row = QHBoxLayout()
        self.question_input = QLineEdit()
        self.question_input.setPlaceholderText(
            "Zadaj pytanie do bazy notatek (np. 'W jakim pliku znajduje się serwer MCP?')..."
        )
        self.question_input.setMinimumHeight(38)
        self.question_input.returnPressed.connect(self._run_query)
        input_row.addWidget(self.question_input, stretch=1)

        self.search_btn = QPushButton("Szukaj")
        self.search_btn.setIcon(svg_icon("play", "#ffffff", 14))
        self.search_btn.setIconSize(icon_size(14))
        self.search_btn.setMinimumHeight(38)
        self.search_btn.setMinimumWidth(110)
        self.search_btn.clicked.connect(self._run_query)
        input_row.addWidget(self.search_btn)
        q_layout.addLayout(input_row)

        chips_1 = QHBoxLayout()
        chips_1.setSpacing(6)
        chips_2 = QHBoxLayout()
        chips_2.setSpacing(6)
        presets = [
            (
                "book-open",
                "#c4b5fd",
                "Serwer MCP (answer)",
                "W jakim pliku znajduje się lokalny serwer MCP i jaki transport wykorzystuje?",
            ),
            (
                "shield",
                "#6ee7b7",
                "Path Traversal (answer)",
                "Jak LoomVault AI chroni przed atakami Path Traversal i jakie rozszerzenia plików są dozwolone?",
            ),
            (
                "ban",
                "#fca5a5",
                "Oracle 23ai (abstain)",
                "Jaka jest dokładna cena licencji enterprise bazy danych Oracle 23ai w 2026 roku?",
            ),
            ("help-circle", "#7dd3fc", "Niejednoznaczne (ask_user)", "wyjaśnij to"),
            (
                "list",
                "#fcd34d",
                "Lista plików (use_tool)",
                "Jakie notatki znajdują się w bazie?",
            ),
        ]
        for idx, (icon_name, icon_color, label, prompt) in enumerate(presets):
            btn = QPushButton(label)
            btn.setIcon(svg_icon(icon_name, icon_color, 14))
            btn.setIconSize(icon_size(14))
            btn.setProperty("class", "chip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c, q=prompt: self._run_preset(q))
            (chips_1 if idx < 3 else chips_2).addWidget(btn)
        chips_1.addStretch()
        chips_2.addStretch()
        q_layout.addLayout(chips_1)
        q_layout.addLayout(chips_2)

        layout.addWidget(query_card)

        # Dolna część: odpowiedź | kroki grafu i źródła
        splitter = QSplitter(Qt.Orientation.Horizontal)

        ans_card = QFrame()
        ans_card.setProperty("class", "card")
        ans_layout = QVBoxLayout(ans_card)
        ans_layout.setContentsMargins(14, 14, 14, 14)
        ans_layout.setSpacing(8)

        ans_top = QHBoxLayout()
        ans_lbl = QLabel("Odpowiedź i zweryfikowane cytowania")
        ans_lbl.setProperty("class", "sectionTitle")
        ans_top.addWidget(ans_lbl)
        ans_top.addStretch()

        self.decision_badge = QLabel("Gotowy")
        self.decision_badge.setStyleSheet(_pill("#c4b5fd", "#272047", "#5b44a6"))
        ans_top.addWidget(self.decision_badge)
        ans_layout.addLayout(ans_top)

        self.answer_view = QTextEdit()
        self.answer_view.setReadOnly(True)
        apply_rich_document_css(self.answer_view)
        self.answer_view.setPlaceholderText(
            "Wybierz jedno z pytań powyżej lub wpisz własne, aby uruchomić graf LangGraph."
        )
        ans_layout.addWidget(self.answer_view, stretch=1)

        footer = QHBoxLayout()
        self.citations_label = QLabel("Cytowania: —")
        self.citations_label.setProperty("class", "muted")
        footer.addWidget(self.citations_label, stretch=1)

        self.open_trace_btn = QPushButton("Otwórz ślad w Historii")
        self.open_trace_btn.setProperty("class", "secondary")
        self.open_trace_btn.setEnabled(False)
        self.open_trace_btn.clicked.connect(self._emit_open_trace)
        footer.addWidget(self.open_trace_btn)
        ans_layout.addLayout(footer)
        splitter.addWidget(ans_card)

        steps_card = QFrame()
        steps_card.setProperty("class", "card")
        st_layout = QVBoxLayout(steps_card)
        st_layout.setContentsMargins(14, 14, 14, 14)
        st_layout.setSpacing(8)

        st_lbl = QLabel("Przebieg grafu i pobrane fragmenty")
        st_lbl.setProperty("class", "sectionTitle")
        st_layout.addWidget(st_lbl)

        self.steps_view = QTextEdit()
        self.steps_view.setReadOnly(True)
        apply_rich_document_css(self.steps_view)
        st_layout.addWidget(self.steps_view, stretch=1)
        splitter.addWidget(steps_card)

        splitter.setSizes([580, 440])
        layout.addWidget(splitter, stretch=1)

    def _invalidate_index(self) -> None:
        self._cached_index = None
        self.decision_badge.setText("Indeks do przebudowy")
        self.decision_badge.setStyleSheet(_pill("#fcd34d", "#332813", "#6b501e"))

    def _set_cached_index(self, index: VaultIndex) -> None:
        self._cached_index = index

    def _run_preset(self, question: str) -> None:
        self.question_input.setText(question)
        self._run_query()

    def _run_query(self) -> None:
        question = self.question_input.text().strip()
        if not question:
            return
        self.search_btn.setEnabled(False)
        self.open_trace_btn.setEnabled(False)
        self.decision_badge.setText("Wyszukiwanie (LangGraph)...")
        self.decision_badge.setStyleSheet(_pill("#fcd34d", "#332813", "#6b501e"))
        self.answer_view.clear()
        self.steps_view.clear()

        trace_path = (
            Path("traces") / f"rag_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self._worker_thread = QThread()
        self._worker = RAGWorker(
            question=question,
            vault_dir=self.vault_dir,
            cached_index=self._cached_index,
            min_score=self.min_score_spin.value(),
            trace_path=trace_path,
            on_index_ready=self._set_cached_index,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_finished)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.error_occurred.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_finished(self, state: dict[str, Any], trace_path_str: str) -> None:
        self.search_btn.setEnabled(True)
        self._last_trace = Path(trace_path_str)
        self.open_trace_btn.setEnabled(True)

        decision = str(state.get("decision") or "unknown")
        palette = {
            "answer": ("#34d399", "#132a24", "#1f5948"),
            "abstain": ("#fca5a5", "#2d191e", "#6b2d3c"),
            "ask_user": ("#7dd3fc", "#152b3b", "#2a5d7c"),
            "use_tool": ("#fcd34d", "#332813", "#6b501e"),
        }
        fg, bg, border = palette.get(decision, ("#c4b5fd", "#272047", "#5b44a6"))
        self.decision_badge.setText(f"Decyzja: {decision}")
        self.decision_badge.setStyleSheet(_pill(fg, bg, border))

        self.answer_view.setHtml(render_rich_markdown(str(state.get("answer") or "")))

        valid = state.get("citations") or []
        invalid = state.get("invalid_citations") or []
        self.citations_label.setText(
            f"Cytowania OK: {', '.join(valid) if valid else 'brak'}  |  "
            f"Odrzucone: {', '.join(invalid) if invalid else '0'}"
        )

        blocks = ["<b style='color:#c4b5fd;'>Ścieżka decyzyjna grafu:</b><br>"]
        for step in state.get("steps_log") or []:
            blocks.append(
                f"<div style='margin:4px 0; padding:5px 8px; background:#181c28; "
                f"border-left:3px solid #7c5cff; border-radius:4px;'>"
                f"{html.escape(step)}</div>"
            )

        chunks = state.get("retrieved_chunks") or []
        if chunks:
            blocks.append(
                "<br><b style='color:#7dd3fc;'>Pobrane fragmenty (top-k):</b>"
            )
            for ch in chunks:
                src = html.escape(str(ch.get("source", "")))
                hd = html.escape(str(ch.get("heading", "")))
                score = ch.get("score", 0.0)
                snippet = html.escape(str(ch.get("text", ""))[:180]).replace(
                    "\n", "<br>"
                )
                blocks.append(
                    f"<div style='margin:5px 0; padding:7px; background:#142220; "
                    f"border-left:3px solid #10b981; border-radius:5px;'>"
                    f"<b>{src}</b> — {hd} <span style='color:#8b92a8;'>(score: {score})</span>"
                    f"<div style='margin-top:3px; color:#c7cde0; font-size:12px;'>{snippet}...</div></div>"
                )
        self.steps_view.setHtml("".join(blocks))

    def _on_error(self, err_msg: str) -> None:
        self.search_btn.setEnabled(True)
        self.decision_badge.setText("Błąd RAG")
        self.decision_badge.setStyleSheet(_pill("#fca5a5", "#2d191e", "#6b2d3c"))
        self.answer_view.setPlainText(f"Błąd uruchamiania grafu RAG:\n{err_msg}")

    def _emit_open_trace(self) -> None:
        if self._last_trace:
            self.trace_saved.emit(self._last_trace)
