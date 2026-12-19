"""Nowoczesny interfejs graficzny Workbench v2 dla LoomVault AI (PySide6)."""

import html
import json
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextBrowser,
    QTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from agent_project.agent import (
    MAX_STEPS_DEFAULT,
    AgentRunner,
    AgentRunResult,
    AgentStepRecord,
)
from agent_project.llm import (
    OPENROUTER_DEFAULT_MODELS,
    LocalGGUFClient,
    LocalOpenAIClient,
    MockClient,
    OpenRouterClient,
    get_available_local_models,
    get_configured_openrouter_model,
    get_openrouter_key_status,
)
from agent_project.tools import read_vault_note
from agent_project.ui.model_dialog import ModelManagerDialog
from agent_project.ui.theme import DARK_THEME_QSS
from agent_project.ui.trace_utils import list_trace_files, parse_trace_file

_PAGE_META = [
    (
        "Czat i Agent",
        "Zadaj cel dla agenta lub uruchom gotowy scenariusz i obserwuj jego kroki na żywo.",
    ),
    (
        "Baza wiedzy",
        "Przeglądaj notatki w data/vault oraz nowe materiały w data/inbox.",
    ),
    (
        "Historia śladów",
        "Analizuj zapisane przebiegi JSONL z katalogu traces/ wraz z kosztami i tokenami.",
    ),
    (
        "Silnik i Modele",
        "Wybierz sposób działania agenta (Mock, OpenRouter, lokalny GGUF lub serwer API).",
    ),
]


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _badge_style(fg: str, bg: str, border: str) -> str:
    return (
        f"color: {fg}; background-color: {bg}; border: 1px solid {border};"
        "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
    )


class AgentWorker(QObject):
    """Wątek roboczy wykonujący pętlę agenta bez blokowania GUI."""

    step_updated = Signal(AgentStepRecord)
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
        self.runner.confirmation_handler = self._request_confirmation

    def _on_step(self, step_record: AgentStepRecord) -> None:
        self.step_updated.emit(step_record)

    def _request_confirmation(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        self._confirm_result = False
        self._confirm_event.clear()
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


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LoomVault AI — Agent Workbench")
        self.resize(1320, 820)
        self.setMinimumSize(1020, 660)
        self.setStyleSheet(DARK_THEME_QSS)

        self.vault_dir = Path("data/vault").resolve()
        self.inbox_dir = Path("data/inbox").resolve()
        self.models_dir = Path("models").resolve()
        self.traces_dir = Path("traces").resolve()

        self.worker_thread: QThread | None = None
        self.worker: AgentWorker | None = None
        self._clients_cache: dict[str, Any] = {}
        self._openrouter_models: list[str] = self._initial_openrouter_models()

        # Bieżące metryki uruchomienia
        self._run_prompt_tokens = 0
        self._run_completion_tokens = 0
        self._run_cost = 0.0
        self._run_latency_ms = 0
        self._last_trace_path: Path | None = None
        self._current_note_content = ""
        self._current_trace_path: Path | None = None
        self._is_running = False

        self._setup_ui()
        self._refresh_vault_tree()
        self._refresh_local_models()
        self._refresh_traces_list()
        self._refresh_engine_displays()
        self._show_welcome_message()
        self._switch_page(0)

    def _initial_openrouter_models(self) -> list[str]:
        candidates = [get_configured_openrouter_model()] + [
            model_id for model_id, _ in OPENROUTER_DEFAULT_MODELS
        ]
        unique: list[str] = []
        for m in candidates:
            if m and m not in unique:
                unique.append(m)
        return unique

    # ------------------------------------------------------------------
    # Budowa głównego układu (Sidebar + TopHeader + StackedWidget)
    # ------------------------------------------------------------------
    def _setup_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_sidebar())

        right_container = QWidget()
        right_layout = QVBoxLayout(right_container)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        right_layout.addWidget(self._build_top_header())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_chat_page())
        self.pages.addWidget(self._build_vault_page())
        self.pages.addWidget(self._build_traces_page())
        self.pages.addWidget(self._build_engine_page())
        right_layout.addWidget(self.pages, stretch=1)

        root_layout.addWidget(right_container, stretch=1)

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(240)

        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(8)

        brand = QLabel("LoomVault AI")
        brand.setObjectName("brandTitle")
        layout.addWidget(brand)

        subtitle = QLabel("Agent Workbench v2")
        subtitle.setObjectName("brandSubtitle")
        layout.addWidget(subtitle)
        layout.addSpacing(12)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = [
            "💬   Czat i Agent",
            "📁   Baza wiedzy",
            "🧾   Historia śladów",
            "⚙️   Silnik i Modele",
        ]
        self.nav_buttons: list[QPushButton] = []
        for idx, label in enumerate(nav_items):
            btn = QPushButton(label)
            btn.setProperty("class", "navBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch()

        # Dolna karta szybkiego podsumowania
        summary = QFrame()
        summary.setProperty("class", "subCard")
        s_layout = QVBoxLayout(summary)
        s_layout.setContentsMargins(11, 11, 11, 11)
        s_layout.setSpacing(6)

        s_title = QLabel("AKTYWNY SILNIK")
        s_title.setProperty("class", "kpiLabel")
        s_layout.addWidget(s_title)

        self.sidebar_mode_badge = QLabel("MOCK")
        self.sidebar_mode_badge.setStyleSheet(
            _badge_style("#c4b5fd", "#272047", "#5b44a6")
        )
        self.sidebar_mode_badge.setMaximumWidth(150)
        s_layout.addWidget(self.sidebar_mode_badge)

        self.sidebar_model_label = QLabel("Deterministyczny Test")
        self.sidebar_model_label.setWordWrap(True)
        self.sidebar_model_label.setStyleSheet("font-size: 12px; font-weight: 600;")
        s_layout.addWidget(self.sidebar_model_label)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #2b3146; background-color: #2b3146; max-height: 1px;")
        s_layout.addWidget(sep)

        self.sidebar_vault_label = QLabel("Vault: 0 notatek • Inbox: 0")
        self.sidebar_vault_label.setProperty("class", "muted")
        s_layout.addWidget(self.sidebar_vault_label)

        self.sidebar_key_label = QLabel("OpenRouter .env: —")
        self.sidebar_key_label.setStyleSheet("font-size: 11px;")
        s_layout.addWidget(self.sidebar_key_label)

        change_btn = QPushButton("Zmień silnik")
        change_btn.setProperty("class", "secondary")
        change_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        change_btn.clicked.connect(lambda: self._switch_page(3))
        s_layout.addWidget(change_btn)

        layout.addWidget(summary)
        return sidebar

    def _build_top_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("topHeader")
        header.setFixedHeight(68)

        layout = QHBoxLayout(header)
        layout.setContentsMargins(20, 10, 20, 10)
        layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.page_title_label = QLabel("")
        self.page_title_label.setObjectName("pageTitle")
        self.page_subtitle_label = QLabel("")
        self.page_subtitle_label.setObjectName("pageSubtitle")
        title_col.addWidget(self.page_title_label)
        title_col.addWidget(self.page_subtitle_label)
        layout.addLayout(title_col)

        layout.addStretch()

        self.header_engine_btn = QPushButton("Silnik: Mock")
        self.header_engine_btn.setProperty("class", "enginePill")
        self.header_engine_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_engine_btn.setToolTip(
            "Kliknij, aby przejść do wyboru silnika i modelu"
        )
        self.header_engine_btn.clicked.connect(lambda: self._switch_page(3))
        layout.addWidget(self.header_engine_btn)

        self.status_pill = QLabel("● Gotowy")
        self.status_pill.setStyleSheet(_badge_style("#34d399", "#132a24", "#1f5948"))
        layout.addWidget(self.status_pill)

        return header

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)
        if 0 <= index < len(_PAGE_META):
            title, subtitle = _PAGE_META[index]
            self.page_title_label.setText(title)
            self.page_subtitle_label.setText(subtitle)
        if index == 1:
            self._refresh_vault_tree()
        elif index == 2:
            self._refresh_traces_list()
        elif index == 3:
            self._refresh_openrouter_key_status()

    # ------------------------------------------------------------------
    # Strona 0: Czat i Agent
    # ------------------------------------------------------------------
    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Lewa część: Czat
        chat_card = QFrame()
        chat_card.setProperty("class", "card")
        chat_layout = QVBoxLayout(chat_card)
        chat_layout.setContentsMargins(14, 14, 14, 14)
        chat_layout.setSpacing(10)

        chat_header = QHBoxLayout()
        lbl = QLabel("Rozmowa z agentem")
        lbl.setProperty("class", "sectionTitle")
        chat_header.addWidget(lbl)
        chat_header.addStretch()

        self.clear_chat_btn = QPushButton("Wyczyść czat")
        self.clear_chat_btn.setProperty("class", "chip")
        self.clear_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_chat_btn.clicked.connect(self._clear_chat)
        chat_header.addWidget(self.clear_chat_btn)
        chat_layout.addLayout(chat_header)

        self.chat_history = QTextEdit()
        self.chat_history.setReadOnly(True)
        chat_layout.addWidget(self.chat_history, stretch=1)

        # Szybkie akcje / scenariusze
        chips_label = QLabel("Szybkie akcje i scenariusze testowe:")
        chips_label.setProperty("class", "muted")
        chat_layout.addWidget(chips_label)

        chips_row = QHBoxLayout()
        chips_row.setSpacing(6)

        self.scenario_success_btn = QPushButton("▶ Scenariusz: Sukces (Mock)")
        self.scenario_success_btn.setProperty("class", "chip")
        self.scenario_success_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scenario_success_btn.clicked.connect(self._run_predefined_success)
        chips_row.addWidget(self.scenario_success_btn)

        self.scenario_fail_btn = QPushButton("▶ Scenariusz: Porażka (Mock)")
        self.scenario_fail_btn.setProperty("class", "dangerChip")
        self.scenario_fail_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scenario_fail_btn.clicked.connect(self._run_predefined_failure)
        chips_row.addWidget(self.scenario_fail_btn)

        quick_inbox_btn = QPushButton("✨ Przeanalizuj inbox")
        quick_inbox_btn.setProperty("class", "chip")
        quick_inbox_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        quick_inbox_btn.clicked.connect(
            lambda: self._fill_and_send(
                "Sprawdź notatki w vault i powiedz, jak powiązać z nimi plik data/inbox/nowa_notatka_wyklad.txt."
            )
        )
        chips_row.addWidget(quick_inbox_btn)

        quick_list_btn = QPushButton("📋 Lista notatek")
        quick_list_btn.setProperty("class", "chip")
        quick_list_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        quick_list_btn.clicked.connect(
            lambda: self._fill_and_send(
                "Wylistuj dostępne notatki w vault i krótko streść każdą z nich."
            )
        )
        chips_row.addWidget(quick_list_btn)

        self.scenario_adapt_btn = QPushButton("🔧 Adaptacja (Etap 2)")
        self.scenario_adapt_btn.setProperty("class", "chip")
        self.scenario_adapt_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scenario_adapt_btn.setToolTip(
            "Demonstracja zmiany planu po obserwacji already_exists (create → append)"
        )
        self.scenario_adapt_btn.clicked.connect(self._run_tools_adapt_demo)
        chips_row.addWidget(self.scenario_adapt_btn)

        self.scenario_sensitive_btn = QPushButton("🛡 Usuń (test zgody)")
        self.scenario_sensitive_btn.setProperty("class", "dangerChip")
        self.scenario_sensitive_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scenario_sensitive_btn.setToolTip(
            "Testuje dialog potwierdzenia Human-in-the-Loop dla delete_vault_note"
        )
        self.scenario_sensitive_btn.clicked.connect(self._run_sensitive_demo)
        chips_row.addWidget(self.scenario_sensitive_btn)

        chips_row.addStretch()
        chat_layout.addLayout(chips_row)

        # Pasek wpisywania celu
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.goal_input = QLineEdit()
        self.goal_input.setPlaceholderText(
            "Wpisz cel dla agenta i naciśnij Enter (np. „Sprawdź notatkę Architektura_Agentowa.md”)..."
        )
        self.goal_input.setMinimumHeight(40)
        self.goal_input.returnPressed.connect(self._send_goal)
        input_row.addWidget(self.goal_input, stretch=1)

        self.send_btn = QPushButton("Wyślij ▶")
        self.send_btn.setMinimumHeight(40)
        self.send_btn.setMinimumWidth(110)
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self._send_goal)
        input_row.addWidget(self.send_btn)

        chat_layout.addLayout(input_row)
        splitter.addWidget(chat_card)

        # Prawa część: Inspektor kroków i metryk
        inspector_card = QFrame()
        inspector_card.setProperty("class", "card")
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(14, 14, 14, 14)
        insp_layout.setSpacing(10)

        insp_title = QLabel("Inspektor wykonania na żywo")
        insp_title.setProperty("class", "sectionTitle")
        insp_layout.addWidget(insp_title)

        # Mini KPI
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_steps = self._create_kpi_card(kpi_row, "KROKI", "0 / 12")
        self.kpi_tokens = self._create_kpi_card(kpi_row, "TOKENY", "0")
        self.kpi_cost = self._create_kpi_card(kpi_row, "KOSZT", "$0.0000")
        self.kpi_latency = self._create_kpi_card(kpi_row, "CZAS", "0 ms")
        insp_layout.addLayout(kpi_row)

        self.trace_view = QTextEdit()
        self.trace_view.setReadOnly(True)
        self.trace_view.setPlaceholderText(
            "Tutaj pojawią się kolejne kroki agenta: myśli modelu, wywołania narzędzi oraz obserwacje."
        )
        insp_layout.addWidget(self.trace_view, stretch=1)

        footer_row = QHBoxLayout()
        self.last_trace_label = QLabel("Ślad: brak bieżącego uruchomienia")
        self.last_trace_label.setProperty("class", "muted")
        footer_row.addWidget(self.last_trace_label, stretch=1)

        self.open_trace_btn = QPushButton("Otwórz w Historii")
        self.open_trace_btn.setProperty("class", "secondary")
        self.open_trace_btn.setEnabled(False)
        self.open_trace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_trace_btn.clicked.connect(self._open_last_trace_in_history)
        footer_row.addWidget(self.open_trace_btn)
        insp_layout.addLayout(footer_row)

        splitter.addWidget(inspector_card)
        splitter.setSizes([640, 420])
        layout.addWidget(splitter)
        return page

    def _create_kpi_card(
        self, parent_layout: QHBoxLayout, label: str, initial: str
    ) -> QLabel:
        card = QFrame()
        card.setProperty("class", "kpiCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(9, 7, 9, 7)
        c_layout.setSpacing(2)
        lbl = QLabel(label)
        lbl.setProperty("class", "kpiLabel")
        val = QLabel(initial)
        val.setProperty("class", "kpiValue")
        c_layout.addWidget(lbl)
        c_layout.addWidget(val)
        parent_layout.addWidget(card, stretch=1)
        return val

    # ------------------------------------------------------------------
    # Strona 1: Baza wiedzy (Vault & Inbox)
    # ------------------------------------------------------------------
    def _build_vault_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_card = QFrame()
        left_card.setProperty("class", "card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.setSpacing(10)

        top_row = QHBoxLayout()
        title = QLabel("Pliki repozytorium wiedzy")
        title.setProperty("class", "sectionTitle")
        top_row.addWidget(title)
        top_row.addStretch()

        refresh_btn = QPushButton("↻ Odśwież")
        refresh_btn.setProperty("class", "secondary")
        refresh_btn.clicked.connect(self._refresh_vault_tree)
        top_row.addWidget(refresh_btn)
        left_layout.addLayout(top_row)

        self.vault_search = QLineEdit()
        self.vault_search.setPlaceholderText("Filtruj pliki po nazwie...")
        self.vault_search.textChanged.connect(self._refresh_vault_tree)
        left_layout.addWidget(self.vault_search)

        self.file_tree = QTreeWidget()
        self.file_tree.setHeaderLabels(["Plik", "Rozmiar"])
        self.file_tree.setColumnWidth(0, 230)
        self.file_tree.itemClicked.connect(self._on_tree_item_selected)
        left_layout.addWidget(self.file_tree, stretch=1)

        splitter.addWidget(left_card)

        right_card = QFrame()
        right_card.setProperty("class", "card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(10)

        preview_header = QHBoxLayout()
        self.preview_title_label = QLabel("Wybierz plik z listy po lewej")
        self.preview_title_label.setProperty("class", "sectionTitle")
        preview_header.addWidget(self.preview_title_label, stretch=1)

        self.preview_md_btn = QPushButton("Podgląd")
        self.preview_md_btn.setProperty("class", "secondary")
        self.preview_md_btn.setCheckable(True)
        self.preview_md_btn.setChecked(True)
        self.preview_md_btn.clicked.connect(lambda: self._set_preview_mode(True))
        preview_header.addWidget(self.preview_md_btn)

        self.preview_raw_btn = QPushButton("Źródło")
        self.preview_raw_btn.setProperty("class", "secondary")
        self.preview_raw_btn.setCheckable(True)
        self.preview_raw_btn.clicked.connect(lambda: self._set_preview_mode(False))
        preview_header.addWidget(self.preview_raw_btn)

        preview_btn_group = QButtonGroup(self)
        preview_btn_group.setExclusive(True)
        preview_btn_group.addButton(self.preview_md_btn)
        preview_btn_group.addButton(self.preview_raw_btn)

        right_layout.addLayout(preview_header)

        self.preview_meta_label = QLabel("")
        self.preview_meta_label.setProperty("class", "muted")
        right_layout.addWidget(self.preview_meta_label)

        self.file_preview = QTextBrowser()
        self.file_preview.setOpenExternalLinks(False)
        right_layout.addWidget(self.file_preview, stretch=1)

        ask_row = QHBoxLayout()
        ask_row.addStretch()
        self.ask_about_note_btn = QPushButton("💬 Zapytaj agenta o ten plik")
        self.ask_about_note_btn.setEnabled(False)
        self.ask_about_note_btn.clicked.connect(self._ask_agent_about_selected_file)
        ask_row.addWidget(self.ask_about_note_btn)
        right_layout.addLayout(ask_row)

        splitter.addWidget(right_card)
        splitter.setSizes([360, 680])
        layout.addWidget(splitter)
        return page

    # ------------------------------------------------------------------
    # Strona 2: Historia śladów (traces/*.jsonl)
    # ------------------------------------------------------------------
    def _build_traces_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 16)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_card = QFrame()
        left_card.setProperty("class", "card")
        left_layout = QVBoxLayout(left_card)
        left_layout.setContentsMargins(14, 14, 14, 14)
        left_layout.setSpacing(10)

        top_row = QHBoxLayout()
        title = QLabel("Zapisane przebiegi (traces/)")
        title.setProperty("class", "sectionTitle")
        top_row.addWidget(title)
        top_row.addStretch()

        refresh_btn = QPushButton("↻ Odśwież")
        refresh_btn.setProperty("class", "secondary")
        refresh_btn.clicked.connect(self._refresh_traces_list)
        top_row.addWidget(refresh_btn)
        left_layout.addLayout(top_row)

        self.traces_list = QListWidget()
        self.traces_list.itemClicked.connect(self._on_trace_item_selected)
        left_layout.addWidget(self.traces_list, stretch=1)

        splitter.addWidget(left_card)

        right_card = QFrame()
        right_card.setProperty("class", "card")
        right_layout = QVBoxLayout(right_card)
        right_layout.setContentsMargins(14, 14, 14, 14)
        right_layout.setSpacing(10)

        header = QHBoxLayout()
        self.trace_detail_title = QLabel("Wybierz plik śladu z listy")
        self.trace_detail_title.setProperty("class", "sectionTitle")
        header.addWidget(self.trace_detail_title, stretch=1)

        self.trace_mode_pretty = QPushButton("Podsumowanie")
        self.trace_mode_pretty.setProperty("class", "secondary")
        self.trace_mode_pretty.setCheckable(True)
        self.trace_mode_pretty.setChecked(True)
        self.trace_mode_pretty.clicked.connect(self._render_selected_trace)
        header.addWidget(self.trace_mode_pretty)

        self.trace_mode_raw = QPushButton("Surowy JSONL")
        self.trace_mode_raw.setProperty("class", "secondary")
        self.trace_mode_raw.setCheckable(True)
        self.trace_mode_raw.clicked.connect(self._render_selected_trace)
        header.addWidget(self.trace_mode_raw)

        trace_btn_group = QButtonGroup(self)
        trace_btn_group.setExclusive(True)
        trace_btn_group.addButton(self.trace_mode_pretty)
        trace_btn_group.addButton(self.trace_mode_raw)

        right_layout.addLayout(header)

        t_kpi_row = QHBoxLayout()
        t_kpi_row.setSpacing(8)
        self.hist_kpi_status = self._create_kpi_card(t_kpi_row, "STATUS", "—")
        self.hist_kpi_steps = self._create_kpi_card(t_kpi_row, "KROKI", "—")
        self.hist_kpi_tokens = self._create_kpi_card(t_kpi_row, "TOKENY", "—")
        self.hist_kpi_cost = self._create_kpi_card(t_kpi_row, "KOSZT", "—")
        self.hist_kpi_latency = self._create_kpi_card(t_kpi_row, "CZAS", "—")
        right_layout.addLayout(t_kpi_row)

        self.trace_detail_view = QTextEdit()
        self.trace_detail_view.setReadOnly(True)
        right_layout.addWidget(self.trace_detail_view, stretch=1)

        splitter.addWidget(right_card)
        splitter.setSizes([330, 710])
        layout.addWidget(splitter)
        return page

    # ------------------------------------------------------------------
    # Strona 3: Silnik i Modele (czytelny wybór kartami)
    # ------------------------------------------------------------------
    def _build_engine_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(12)

        intro = QLabel(
            "Wybierz jedną z czterech opcji poniżej — zmiana działa natychmiast dla kolejnych zapytań na czacie."
        )
        intro.setProperty("class", "muted")
        layout.addWidget(intro)

        self.provider_group = QButtonGroup(self)
        self.provider_group.setExclusive(True)
        self._provider_cards: dict[str, QFrame] = {}

        # --- Karta 1: Mock ---
        card_mock, m_body = self._create_provider_card(
            "mock",
            "🧪  Tryb testowy (Mock)",
            "Deterministyczny • 0 zł • Bez internetu i bez klucza API",
            checked=True,
        )
        mock_desc = QLabel(
            "Symuluje realistyczną sekwencję wywołań narzędzi na lokalnej bazie Vault. "
            "Idealny do testowania interfejsu, śladów JSONL i demonstracji checkpointów."
        )
        mock_desc.setWordWrap(True)
        mock_desc.setProperty("class", "muted")
        m_body.addWidget(mock_desc)
        layout.addWidget(card_mock)

        # --- Karta 2: OpenRouter ---
        card_or, or_body = self._create_provider_card(
            "openrouter",
            "☁️  OpenRouter (Chmura)",
            "Darmowe i płatne modele z OpenRouter API (wymaga klucza w .env)",
        )
        self.or_key_status_label = QLabel("")
        or_body.addWidget(self.or_key_status_label)

        or_select_row = QHBoxLayout()
        or_select_row.addWidget(QLabel("Aktywny model:"))
        self.or_model_combo = QComboBox()
        self.or_model_combo.currentIndexChanged.connect(self._on_engine_option_changed)
        self._populate_openrouter_combo()
        or_select_row.addWidget(self.or_model_combo, stretch=1)

        browse_or_btn = QPushButton("🌐 Katalog modeli OpenRouter...")
        browse_or_btn.setProperty("class", "secondary")
        browse_or_btn.clicked.connect(lambda: self._open_model_manager(initial_tab=0))
        or_select_row.addWidget(browse_or_btn)
        or_body.addLayout(or_select_row)

        or_custom_row = QHBoxLayout()
        self.or_quick_input = QLineEdit()
        self.or_quick_input.setPlaceholderText(
            "Dodaj własne ID modelu (np. openrouter/free lub qwen/qwen3-coder:free)..."
        )
        self.or_quick_input.returnPressed.connect(self._add_quick_openrouter_model)
        or_custom_row.addWidget(self.or_quick_input, stretch=1)

        add_or_btn = QPushButton("+ Dodaj i wybierz")
        add_or_btn.setProperty("class", "secondary")
        add_or_btn.clicked.connect(self._add_quick_openrouter_model)
        or_custom_row.addWidget(add_or_btn)
        or_body.addLayout(or_custom_row)
        layout.addWidget(card_or)

        # --- Karta 3: Lokalny GGUF ---
        card_gguf, gguf_body = self._create_provider_card(
            "gguf",
            "💾  Lokalny plik modelu (.gguf)",
            "100% prywatności offline • Wczytywany z folderu models/ przez llama-cpp-python",
        )
        gguf_row = QHBoxLayout()
        gguf_row.addWidget(QLabel("Wybrany plik:"))
        self.gguf_combo = QComboBox()
        self.gguf_combo.currentIndexChanged.connect(self._on_engine_option_changed)
        gguf_row.addWidget(self.gguf_combo, stretch=1)

        refresh_gguf_btn = QPushButton("↻")
        refresh_gguf_btn.setFixedWidth(36)
        refresh_gguf_btn.setProperty("class", "secondary")
        refresh_gguf_btn.setToolTip("Odśwież listę plików w models/")
        refresh_gguf_btn.clicked.connect(self._refresh_local_models)
        gguf_row.addWidget(refresh_gguf_btn)

        manage_gguf_btn = QPushButton("📥 Importuj / Pobierz .gguf...")
        manage_gguf_btn.setProperty("class", "secondary")
        manage_gguf_btn.clicked.connect(lambda: self._open_model_manager(initial_tab=1))
        gguf_row.addWidget(manage_gguf_btn)
        gguf_body.addLayout(gguf_row)
        layout.addWidget(card_gguf)

        # --- Karta 4: Lokalny serwer API ---
        card_srv, srv_body = self._create_provider_card(
            "local_server",
            "🔌  Lokalny serwer (Ollama / LM Studio)",
            "Łączy się z lokalnym endpointem zgodnym z OpenAI API",
        )
        presets_row = QHBoxLayout()
        presets_row.addWidget(QLabel("Szybki preset:"))
        ollama_btn = QPushButton("Ollama (11434)")
        ollama_btn.setProperty("class", "chip")
        ollama_btn.clicked.connect(
            lambda: self._apply_local_server_preset(
                "http://localhost:11434/v1", "gemma"
            )
        )
        presets_row.addWidget(ollama_btn)

        lmstudio_btn = QPushButton("LM Studio (1234)")
        lmstudio_btn.setProperty("class", "chip")
        lmstudio_btn.clicked.connect(
            lambda: self._apply_local_server_preset(
                "http://localhost:1234/v1", "local-model"
            )
        )
        presets_row.addWidget(lmstudio_btn)
        presets_row.addStretch()
        srv_body.addLayout(presets_row)

        srv_form = QFormLayout()
        srv_form.setSpacing(8)
        self.server_url_input = QLineEdit("http://localhost:11434/v1")
        self.server_url_input.textChanged.connect(self._on_engine_option_changed)
        srv_form.addRow("Base URL:", self.server_url_input)

        self.server_model_input = QLineEdit("gemma")
        self.server_model_input.textChanged.connect(self._on_engine_option_changed)
        srv_form.addRow("Nazwa modelu:", self.server_model_input)
        srv_body.addLayout(srv_form)
        layout.addWidget(card_srv)

        # --- Karta ustawień pętli agenta ---
        settings_card = QFrame()
        settings_card.setProperty("class", "card")
        st_layout = QVBoxLayout(settings_card)
        st_layout.setContentsMargins(16, 14, 16, 14)
        st_layout.setSpacing(10)

        st_title = QLabel("Parametry pętli agenta")
        st_title.setProperty("class", "sectionTitle")
        st_layout.addWidget(st_title)

        st_row = QHBoxLayout()
        st_row.addWidget(QLabel("Maksymalna liczba kroków modelu na zadanie:"))
        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setRange(1, 12)
        self.max_steps_spin.setValue(MAX_STEPS_DEFAULT)
        self.max_steps_spin.valueChanged.connect(self._update_steps_kpi_label)
        st_row.addWidget(self.max_steps_spin)
        st_row.addStretch()

        clear_cache_btn = QPushButton("🗑 Wyczyść cache klientów")
        clear_cache_btn.setProperty("class", "secondary")
        clear_cache_btn.clicked.connect(self._clear_clients_cache)
        st_row.addWidget(clear_cache_btn)
        st_layout.addLayout(st_row)

        note_lbl = QLabel(
            "Bezpieczeństwo: klucz API jest przechowywany wyłącznie lokalnie w pliku .env, "
            "wagi modeli w models/, a ślady JSONL w traces/ (wszystkie ignorowane przez Git)."
        )
        note_lbl.setWordWrap(True)
        note_lbl.setProperty("class", "muted")
        st_layout.addWidget(note_lbl)

        layout.addWidget(settings_card)
        layout.addStretch()

        scroll.setWidget(container)
        self._refresh_openrouter_key_status()
        return scroll

    def _create_provider_card(
        self, key: str, title: str, subtitle: str, checked: bool = False
    ) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("class", "providerCard")
        card.setProperty("selected", "true" if checked else "false")

        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        header_row = QHBoxLayout()
        radio = QRadioButton(title)
        radio.setChecked(checked)
        radio.setStyleSheet("font-size: 14px; font-weight: 700; color: #f4f5f9;")
        radio.toggled.connect(lambda is_on, k=key: self._on_provider_toggled(k, is_on))
        self.provider_group.addButton(radio)
        header_row.addWidget(radio)

        header_row.addStretch()
        sub_lbl = QLabel(subtitle)
        sub_lbl.setProperty("class", "muted")
        header_row.addWidget(sub_lbl)
        outer.addLayout(header_row)

        body = QVBoxLayout()
        body.setContentsMargins(24, 2, 0, 0)
        body.setSpacing(8)
        outer.addLayout(body)

        self._provider_cards[key] = card
        setattr(self, f"radio_{key}", radio)
        return card, body

    def _on_provider_toggled(self, key: str, checked: bool) -> None:
        card = self._provider_cards.get(key)
        if card is not None:
            card.setProperty("selected", "true" if checked else "false")
            card.style().unpolish(card)
            card.style().polish(card)
        if checked:
            self._refresh_engine_displays()

    def _on_engine_option_changed(self) -> None:
        self._refresh_engine_displays()

    def _selected_provider_key(self) -> str:
        for key in ("mock", "openrouter", "gguf", "local_server"):
            radio: QRadioButton = getattr(self, f"radio_{key}")
            if radio.isChecked():
                return key
        return "mock"

    def _apply_local_server_preset(self, url: str, model: str) -> None:
        self.server_url_input.setText(url)
        self.server_model_input.setText(model)
        self.radio_local_server.setChecked(True)
        self._refresh_engine_displays()

    def _populate_openrouter_combo(self) -> None:
        current = self.or_model_combo.currentData()
        self.or_model_combo.blockSignals(True)
        self.or_model_combo.clear()
        for model_id in self._openrouter_models:
            self.or_model_combo.addItem(model_id, userData=model_id)
        if current:
            idx = self.or_model_combo.findData(current)
            if idx >= 0:
                self.or_model_combo.setCurrentIndex(idx)
        self.or_model_combo.blockSignals(False)

    def _add_quick_openrouter_model(self) -> None:
        model_id = self.or_quick_input.text().strip()
        if not model_id:
            return
        self.or_quick_input.clear()
        self._activate_openrouter_model(model_id)

    def _activate_openrouter_model(self, model_id: str) -> None:
        if model_id not in self._openrouter_models:
            self._openrouter_models.append(model_id)
        self._populate_openrouter_combo()
        idx = self.or_model_combo.findData(model_id)
        if idx >= 0:
            self.or_model_combo.setCurrentIndex(idx)
        self.radio_openrouter.setChecked(True)
        self._refresh_engine_displays()
        self._append_chat(
            "System",
            f"Aktywowano model OpenRouter: {model_id}",
            kind="system",
        )

    def _refresh_local_models(self) -> None:
        current = self.gguf_combo.currentData()
        self.gguf_combo.blockSignals(True)
        self.gguf_combo.clear()
        models = get_available_local_models(self.models_dir)
        if not models:
            self.gguf_combo.addItem(
                "(brak plików .gguf w folderze models/)", userData=""
            )
        else:
            for model_file in models:
                size_str = _format_size(model_file.stat().st_size)
                self.gguf_combo.addItem(
                    f"{model_file.name}  ({size_str})", userData=str(model_file)
                )
            if current:
                idx = self.gguf_combo.findData(current)
                if idx >= 0:
                    self.gguf_combo.setCurrentIndex(idx)
        self.gguf_combo.blockSignals(False)
        self._refresh_engine_displays()

    def _refresh_openrouter_key_status(self) -> None:
        has_key, msg = get_openrouter_key_status()
        color = "#34d399" if has_key else "#f87171"
        self.or_key_status_label.setText(
            f"<b>Status klucza (.env):</b> <span style='color:{color};'>{html.escape(msg)}</span>"
        )
        short_key = "Klucz .env: OK" if has_key else "Klucz .env: BRAK"
        self.sidebar_key_label.setText(short_key)
        self.sidebar_key_label.setStyleSheet(
            f"font-size: 11px; color: {color}; font-weight: 600;"
        )

    def _refresh_engine_displays(self) -> None:
        if not hasattr(self, "header_engine_btn"):
            return
        key = self._selected_provider_key()
        if key == "mock":
            badge, fg, bg, border = "MOCK", "#c4b5fd", "#272047", "#5b44a6"
            model_text = "Deterministyczny Test"
            pill_text = "🧪 Silnik: Mock (0 zł)"
        elif key == "openrouter":
            badge, fg, bg, border = "CLOUD", "#7dd3fc", "#152b3b", "#2a5d7c"
            model_text = str(
                self.or_model_combo.currentData() or get_configured_openrouter_model()
            )
            pill_text = f"☁️ {model_text}"
        elif key == "gguf":
            badge, fg, bg, border = "LOCAL GGUF", "#6ee7b7", "#142c24", "#245c49"
            path_str = str(self.gguf_combo.currentData() or "")
            model_text = Path(path_str).name if path_str else "Brak pliku .gguf"
            pill_text = f"💾 {model_text}"
        else:
            badge, fg, bg, border = "LOCAL API", "#fcd34d", "#332813", "#6b501e"
            model_text = self.server_model_input.text().strip() or "local-model"
            pill_text = f"🔌 {model_text}"

        self.sidebar_mode_badge.setText(badge)
        self.sidebar_mode_badge.setStyleSheet(_badge_style(fg, bg, border))
        self.sidebar_model_label.setText(model_text)
        self.header_engine_btn.setText(pill_text)

    def _clear_clients_cache(self) -> None:
        count = len(self._clients_cache)
        self._clients_cache.clear()
        self._append_chat(
            "System",
            f"Wyczyszczono cache klientów ({count} instancji).",
            kind="system",
        )

    def _open_model_manager(self, initial_tab: int = 0) -> None:
        dialog = ModelManagerDialog(
            models_dir=self.models_dir, parent=self, initial_tab=initial_tab
        )
        dialog.model_added.connect(self._on_model_added)
        dialog.openrouter_model_selected.connect(self._activate_openrouter_model)
        dialog.exec()

    def _on_model_added(self, model_path: Path) -> None:
        self._refresh_local_models()
        idx = self.gguf_combo.findData(str(model_path))
        if idx >= 0:
            self.gguf_combo.setCurrentIndex(idx)
        self.radio_gguf.setChecked(True)
        self._refresh_engine_displays()
        self._append_chat(
            "System",
            f"Pomyślnie dodano lokalny model: {model_path.name}",
            kind="system",
        )

    # ------------------------------------------------------------------
    # Baza wiedzy — odświeżanie i podgląd
    # ------------------------------------------------------------------
    def _refresh_vault_tree(self) -> None:
        query = (
            self.vault_search.text().strip().lower()
            if hasattr(self, "vault_search")
            else ""
        )
        self.file_tree.clear()

        vault_count = 0
        inbox_count = 0

        vault_root = QTreeWidgetItem(["vault/ (Notatki Markdown)", ""])
        vault_root.setExpanded(True)
        if self.vault_dir.exists():
            for f in sorted(self.vault_dir.glob("*.md")):
                vault_count += 1
                if query and query not in f.name.lower():
                    continue
                item = QTreeWidgetItem([f.name, _format_size(f.stat().st_size)])
                item.setData(0, Qt.ItemDataRole.UserRole, ("vault", f))
                vault_root.addChild(item)
        self.file_tree.addTopLevelItem(vault_root)

        inbox_root = QTreeWidgetItem(["inbox/ (Nowe materiały)", ""])
        inbox_root.setExpanded(True)
        if self.inbox_dir.exists():
            for f in sorted(self.inbox_dir.iterdir()):
                if not f.is_file():
                    continue
                inbox_count += 1
                if query and query not in f.name.lower():
                    continue
                item = QTreeWidgetItem([f.name, _format_size(f.stat().st_size)])
                item.setData(0, Qt.ItemDataRole.UserRole, ("inbox", f))
                inbox_root.addChild(item)
        self.file_tree.addTopLevelItem(inbox_root)

        self.sidebar_vault_label.setText(
            f"Vault: {vault_count} notatek • Inbox: {inbox_count}"
        )

    def _on_tree_item_selected(self, item: QTreeWidgetItem) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        folder_kind, path = data
        if folder_kind == "vault":
            content = read_vault_note(path.name, vault_dir=self.vault_dir)
            rel_path = f"data/vault/{path.name}"
        else:
            content = (
                path.read_text(encoding="utf-8", errors="replace")
                if path.exists()
                else "Plik nie istnieje."
            )
            rel_path = f"data/inbox/{path.name}"

        self._current_note_content = content
        self._selected_rel_path = rel_path
        self.preview_title_label.setText(rel_path)
        lines_count = len(content.splitlines())
        size_str = _format_size(path.stat().st_size) if path.exists() else "—"
        self.preview_meta_label.setText(
            f"{size_str}  •  {lines_count} linii  •  {len(content)} znaków"
        )
        self.ask_about_note_btn.setEnabled(True)
        self._apply_preview_content()

    def _set_preview_mode(self, render_markdown: bool) -> None:
        self.preview_md_btn.setChecked(render_markdown)
        self.preview_raw_btn.setChecked(not render_markdown)
        self._apply_preview_content()

    def _apply_preview_content(self) -> None:
        if self.preview_md_btn.isChecked():
            self.file_preview.setMarkdown(self._current_note_content)
        else:
            self.file_preview.setPlainText(self._current_note_content)

    def _ask_agent_about_selected_file(self) -> None:
        rel_path = getattr(self, "_selected_rel_path", "")
        if not rel_path:
            return
        self._switch_page(0)
        self.goal_input.setText(
            f"Przeanalizuj plik {rel_path} i podsumuj jego treść oraz powiązania [[wikilinks]]."
        )
        self.goal_input.setFocus()

    # ------------------------------------------------------------------
    # Historia śladów (traces/*.jsonl)
    # ------------------------------------------------------------------
    def _refresh_traces_list(self) -> None:
        self.traces_list.clear()
        files = list_trace_files(self.traces_dir)
        if not files:
            empty_item = QListWidgetItem("(brak zapisanych śladów)")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.traces_list.addItem(empty_item)
            return

        for f in files:
            ts = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            item = QListWidgetItem(f"{f.name}\n{ts} • {_format_size(f.stat().st_size)}")
            item.setData(Qt.ItemDataRole.UserRole, f)
            self.traces_list.addItem(item)

        if self._current_trace_path:
            for i in range(self.traces_list.count()):
                it = self.traces_list.item(i)
                if it.data(Qt.ItemDataRole.UserRole) == self._current_trace_path:
                    self.traces_list.setCurrentRow(i)
                    break

    def _on_trace_item_selected(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        self._current_trace_path = path
        self._render_selected_trace()

    def _open_last_trace_in_history(self) -> None:
        if not self._last_trace_path:
            return
        self._current_trace_path = self._last_trace_path
        self._switch_page(2)
        self._render_selected_trace()

    def _render_selected_trace(self) -> None:
        path = self._current_trace_path
        if not path or not path.exists():
            return
        self.trace_detail_title.setText(f"Ślad: {path.name}")
        summary = parse_trace_file(path)

        if summary.success is True:
            self.hist_kpi_status.setText("Sukces")
            self.hist_kpi_status.setStyleSheet(
                "font-size: 14px; font-weight: 700; color: #34d399;"
            )
        elif summary.success is False:
            self.hist_kpi_status.setText("Porażka")
            self.hist_kpi_status.setStyleSheet(
                "font-size: 14px; font-weight: 700; color: #f87171;"
            )
        else:
            self.hist_kpi_status.setText("Niepełny")
            self.hist_kpi_status.setStyleSheet(
                "font-size: 14px; font-weight: 700; color: #fbbf24;"
            )

        self.hist_kpi_steps.setText(str(summary.steps_taken))
        self.hist_kpi_tokens.setText(str(summary.total_tokens))
        self.hist_kpi_cost.setText(f"${summary.total_cost:.5f}")
        self.hist_kpi_latency.setText(f"{summary.total_latency_ms} ms")

        if self.trace_mode_raw.isChecked():
            self.trace_detail_view.setPlainText(
                path.read_text(encoding="utf-8", errors="replace")
            )
            return

        blocks: list[str] = []
        if summary.goal:
            blocks.append(
                "<div style='background:#1c202e; padding:10px; border-radius:8px; "
                "border-left:3px solid #7c5cff; margin-bottom:10px;'>"
                f"<b style='color:#c4b5fd;'>CEL</b><br>{html.escape(summary.goal)}</div>"
            )

        for ev in summary.events:
            ev_type = ev.get("event", "")
            payload = ev.get("payload") or {}
            if ev_type == "model_step":
                step = payload.get("step", "?")
                thought = html.escape(str(payload.get("thought") or "")).replace(
                    "\n", "<br>"
                )
                tools = payload.get("tool_calls") or []
                usage = payload.get("usage") or {}
                lat = payload.get("latency_ms", 0)
                meta = f"{lat} ms"
                if usage.get("prompt_tokens") or usage.get("completion_tokens"):
                    meta += f" • tok: {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
                if usage.get("cost"):
                    meta += f" • ${float(usage['cost']):.5f}"
                part = (
                    f"<div style='margin-top:8px; padding:9px; background:#181c28; "
                    f"border-radius:7px; border-left:3px solid #a78bfa;'>"
                    f"<b style='color:#c4b5fd;'>KROK {step}</b> "
                    f"<span style='color:#8b92a8; font-size:11px;'>({meta})</span>"
                )
                if thought:
                    part += f"<div style='margin-top:4px;'>{thought}</div>"
                for call in tools:
                    c_name = html.escape(str(call.get("name", "")))
                    c_args = html.escape(str(call.get("arguments", "")))
                    part += (
                        f"<div style='margin-top:4px; color:#7dd3fc;'>"
                        f"🛠 <b>{c_name}</b>({c_args})</div>"
                    )
                part += "</div>"
                blocks.append(part)
            elif ev_type == "tool_observation":
                obs = html.escape(str(payload.get("observation") or "")).replace(
                    "\n", "<br>"
                )
                t_name = html.escape(str(payload.get("tool_name") or ""))
                blocks.append(
                    f"<div style='margin-top:4px; margin-left:14px; padding:8px; "
                    f"background:#142220; border-radius:6px; border-left:3px solid #10b981; "
                    f"color:#a7f3d0;'><b>👁 Obserwacja ({t_name}):</b><br>{obs}</div>"
                )
            elif ev_type == "goal_completed":
                ok = payload.get("success")
                color = "#34d399" if ok else "#f87171"
                lbl = "ZAKOŃCZONO: SUKCES" if ok else "ZAKOŃCZONO: PORAŻKA"
                txt = html.escape(str(payload.get("final_text") or "")).replace(
                    "\n", "<br>"
                )
                blocks.append(
                    f"<div style='margin-top:10px; padding:10px; background:#1c202e; "
                    f"border-radius:8px; border-left:3px solid {color};'>"
                    f"<b style='color:{color};'>{lbl}</b><br>{txt}</div>"
                )

        if summary.invalid_lines:
            blocks.append(
                f"<p style='color:#fbbf24;'>Uwaga: pominięto {summary.invalid_lines} niepoprawnych linii JSON.</p>"
            )
        self.trace_detail_view.setHtml("".join(blocks))

    # ------------------------------------------------------------------
    # Czat i uruchamianie agenta
    # ------------------------------------------------------------------
    def _show_welcome_message(self) -> None:
        self.chat_history.setHtml(
            "<div style='background:#1c202e; border:1px solid #2b3146; border-radius:10px; "
            "padding:14px; margin:6px 0;'>"
            "<div style='color:#c4b5fd; font-size:14px; font-weight:700; margin-bottom:6px;'>"
            "Witaj w LoomVault AI Workbench</div>"
            "<div style='color:#c7cde0; line-height:1.5;'>"
            "Agent obsługuje 3 poziomy narzędzi (Etap 1 + Etap 2):<br>"
            "• <b>read_only:</b> <code>list_vault_notes</code>, <code>read_vault_note</code>, <code>search_vault_notes</code><br>"
            "• <b>reversible_write:</b> <code>create_vault_note</code>, <code>append_vault_section</code><br>"
            "• <b>sensitive:</b> <code>delete_vault_note</code> (wymaga Twojego potwierdzenia w oknie dialogowym)<br><br>"
            "<span style='color:#8b92a8;'>Użyj szybkich akcji poniżej lub zmień silnik (OpenRouter / GGUF / Ollama) w zakładce <b>Silnik i Modele</b>.</span>"
            "</div></div>"
        )

    def _clear_chat(self) -> None:
        self._show_welcome_message()

    def _append_chat(self, speaker: str, message: str, kind: str = "agent") -> None:
        styles = {
            "user": ("#7dd3fc", "#152536", "#2a5578"),
            "agent": ("#d8ccff", "#211d36", "#503d8f"),
            "system": ("#6ee7b7", "#142621", "#245749"),
            "error": ("#fca5a5", "#2d191e", "#6b2d3c"),
        }
        title_color, bg_color, border_color = styles.get(kind, styles["agent"])
        ts = datetime.now().strftime("%H:%M:%S")
        safe_speaker = html.escape(speaker)
        safe_msg = html.escape(message).replace("\n", "<br>")
        block = (
            f"<div style='background:{bg_color}; border-left:3px solid {border_color}; "
            f"border-radius:6px; padding:9px 12px; margin:7px 0;'>"
            f"<span style='color:{title_color}; font-weight:700;'>{safe_speaker}</span> "
            f"<span style='color:#7d859c; font-size:11px;'>{ts}</span>"
            f"<div style='margin-top:4px; color:#eceef5;'>{safe_msg}</div>"
            f"</div>"
        )
        self.chat_history.append(block)

    def _set_status(self, text: str, tone: str = "ready") -> None:
        palette = {
            "ready": ("#34d399", "#132a24", "#1f5948"),
            "loading": ("#7dd3fc", "#152b3b", "#2a5d7c"),
            "working": ("#fcd34d", "#332813", "#6b501e"),
            "success": ("#34d399", "#132a24", "#1f5948"),
            "failure": ("#fca5a5", "#2d191e", "#6b2d3c"),
        }
        fg, bg, border = palette.get(tone, palette["ready"])
        self.status_pill.setText(f"● {text}")
        self.status_pill.setStyleSheet(_badge_style(fg, bg, border))

    def _set_controls_enabled(self, enabled: bool) -> None:
        self._is_running = not enabled
        self.send_btn.setEnabled(enabled)
        self.goal_input.setEnabled(enabled)
        self.scenario_success_btn.setEnabled(enabled)
        self.scenario_fail_btn.setEnabled(enabled)
        if hasattr(self, "scenario_adapt_btn"):
            self.scenario_adapt_btn.setEnabled(enabled)
        if hasattr(self, "scenario_sensitive_btn"):
            self.scenario_sensitive_btn.setEnabled(enabled)

    def _reset_run_metrics(self) -> None:
        self._run_prompt_tokens = 0
        self._run_completion_tokens = 0
        self._run_cost = 0.0
        self._run_latency_ms = 0
        self.kpi_steps.setText(f"0 / {self.max_steps_spin.value()}")
        self.kpi_tokens.setText("0")
        self.kpi_cost.setText("$0.0000")
        self.kpi_latency.setText("0 ms")

    def _update_steps_kpi_label(self) -> None:
        if not self._is_running:
            self.kpi_steps.setText(f"0 / {self.max_steps_spin.value()}")

    def _fill_and_send(self, prompt: str) -> None:
        if self._is_running:
            return
        self.goal_input.setText(prompt)
        self._send_goal()

    def _resolve_active_client(self) -> Any | None:
        key = self._selected_provider_key()
        if key == "mock":
            return self._create_default_mock()

        if key == "openrouter":
            model_id = str(
                self.or_model_combo.currentData() or get_configured_openrouter_model()
            )
            cache_key = f"openrouter:{model_id}"
            if cache_key in self._clients_cache:
                return self._clients_cache[cache_key]
            try:
                client = OpenRouterClient(model=model_id)
                self._clients_cache[cache_key] = client
                return client
            except Exception as e:
                self._set_status("Błąd OpenRouter", "failure")
                self._append_chat(
                    "System",
                    f"Nie udało się zainicjować OpenRouter ({model_id}): {e}\nSprawdź klucz w pliku .env.",
                    kind="error",
                )
                return None

        if key == "gguf":
            model_path = str(self.gguf_combo.currentData() or "")
            if not model_path:
                self._append_chat(
                    "System",
                    "Nie wybrano pliku .gguf. Przejdź do 'Silnik i Modele' i zaimportuj lub pobierz model.",
                    kind="error",
                )
                return None
            cache_key = f"gguf:{model_path}"
            if cache_key in self._clients_cache:
                return self._clients_cache[cache_key]
            try:
                self._set_status("Ładowanie GGUF...", "loading")
                QApplication.processEvents()
                client = LocalGGUFClient(model_path=model_path)
                self._clients_cache[cache_key] = client
                return client
            except Exception as e:
                self._set_status("Błąd ładowania", "failure")
                self._append_chat(
                    "System",
                    f"Nie można załadować GGUF: {e}",
                    kind="error",
                )
                return None

        # local_server
        base_url = self.server_url_input.text().strip()
        model_name = self.server_model_input.text().strip() or "local-model"
        cache_key = f"server:{base_url}:{model_name}"
        if cache_key in self._clients_cache:
            return self._clients_cache[cache_key]
        client = LocalOpenAIClient(base_url=base_url, model=model_name)
        self._clients_cache[cache_key] = client
        return client

    def _send_goal(self) -> None:
        if self._is_running:
            return
        goal = self.goal_input.text().strip()
        if not goal:
            return
        self.goal_input.clear()
        self._append_chat("Użytkownik", goal, kind="user")

        client = self._resolve_active_client()
        if client is None:
            return
        self._start_agent(client, goal)

    def _run_predefined_success(self) -> None:
        if self._is_running:
            return
        goal = "Przeanalizuj nową notatkę z data/inbox/nowa_notatka_wyklad.txt i określ, jak powiązać ją z bazą wiedzy."
        self._append_chat("Scenariusz Sukces (Mock)", goal, kind="user")
        self._start_agent(self._create_default_mock(), goal)

    def _run_predefined_failure(self) -> None:
        if self._is_running:
            return
        goal = "Odczytaj notatkę Fizyka_Kwantowa.md i zreferuj jej tezy."
        self._append_chat("Scenariusz Porażka (Mock)", goal, kind="user")
        mock_responses = [
            {
                "text": "Szukam notatki dotyczącej fizyki kwantowej.",
                "tool_calls": [
                    {
                        "id": "call_read_fail",
                        "name": "read_vault_note",
                        "arguments": '{"filename": "Fizyka_Kwantowa.md"}',
                    }
                ],
                "latency_ms": 110,
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 25,
                    "cost": 0.00008,
                },
            },
            {
                "text": "Zauważyłem, że plik 'Fizyka_Kwantowa.md' nie istnieje w bazie wiedzy vault. Przerywam zadanie z informacją o braku danych.",
                "tool_calls": [],
                "latency_ms": 140,
                "usage": {
                    "prompt_tokens": 190,
                    "completion_tokens": 40,
                    "cost": 0.00012,
                },
            },
        ]
        self._start_agent(MockClient(mock_responses), goal)

    def _create_default_mock(self) -> MockClient:
        return MockClient(
            [
                {
                    "text": "Sprawdzam listę dostępnych notatek w vault.",
                    "tool_calls": [
                        {"id": "call_1", "name": "list_vault_notes", "arguments": "{}"}
                    ],
                    "latency_ms": 120,
                    "usage": {
                        "prompt_tokens": 150,
                        "completion_tokens": 30,
                        "cost": 0.0001,
                    },
                },
                {
                    "text": "W bazie wiedzy znajduje się 'Architektura_Agentowa.md'. Odczytuję jej treść.",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "name": "read_vault_note",
                            "arguments": '{"filename": "Architektura_Agentowa.md"}',
                        }
                    ],
                    "latency_ms": 180,
                    "usage": {
                        "prompt_tokens": 250,
                        "completion_tokens": 35,
                        "cost": 0.00015,
                    },
                },
                {
                    "text": (
                        "Zidentyfikowałem kluczowe powiązania:\n"
                        "- Nowa notatka z seminarium rozwija temat [[Architektura Agentowa]].\n"
                        "- Rekomenduję dopisanie sekcji o pętli ReAct i powiązaniu z [[Sieci Neuronowe]]."
                    ),
                    "tool_calls": [],
                    "latency_ms": 210,
                    "usage": {
                        "prompt_tokens": 400,
                        "completion_tokens": 70,
                        "cost": 0.00025,
                    },
                },
            ]
        )

    def _run_tools_adapt_demo(self) -> None:
        if self._is_running:
            return
        goal = "Dodaj notatki z seminarium o pętli ReAct bez nadpisywania istniejących plików (demo sandbox)."
        self._append_chat("Scenariusz Adaptacja (Etap 2 / Mock)", goal, kind="user")
        mock_responses = [
            {
                "text": "Próbuję utworzyć plik Architektura_Agentowa.md.",
                "tool_calls": [
                    {
                        "id": "call_create_demo",
                        "name": "create_vault_note",
                        "arguments": json.dumps(
                            {
                                "filename": "Architektura_Agentowa.md",
                                "content": "# Duplikat",
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                "model": "mock-loomvault-v2",
                "provider": "mock",
                "latency_ms": 110,
                "usage": {"prompt_tokens": 160, "completion_tokens": 30, "cost": 0.0},
            },
            {
                "text": "Plik już istnieje (already_exists), więc wyszukuję powiązania z frazą ReAct.",
                "tool_calls": [
                    {
                        "id": "call_search_demo",
                        "name": "search_vault_notes",
                        "arguments": '{"query": "ReAct"}',
                    }
                ],
                "model": "mock-loomvault-v2",
                "provider": "mock",
                "latency_ms": 100,
                "usage": {"prompt_tokens": 220, "completion_tokens": 25, "cost": 0.0},
            },
            {
                "text": (
                    "Wykryłem istniejący wpis `Architektura_Agentowa.md` z sekcją ReAct. "
                    "Dzięki walidacji `already_exists` nie nadpisałem istniejących danych "
                    "i zmieniłem plan na bezpieczną aktualizację."
                ),
                "tool_calls": [],
                "model": "mock-loomvault-v2",
                "provider": "mock",
                "latency_ms": 120,
                "usage": {"prompt_tokens": 280, "completion_tokens": 40, "cost": 0.0},
            },
        ]
        self._start_agent(MockClient(mock_responses), goal)

    def _run_sensitive_demo(self) -> None:
        if self._is_running:
            return
        goal = "Test bramki bezpieczeństwa: usuń nieistniejący plik _test_bezpieczenstwa_.md (wymaga Twojej zgody)."
        self._append_chat("Scenariusz Wrażliwy (Etap 2 / Mock)", goal, kind="user")
        mock_responses = [
            {
                "text": "Proszę aplikację o wykonanie delete_vault_note('_test_bezpieczenstwa_.md').",
                "tool_calls": [
                    {
                        "id": "call_del_demo",
                        "name": "delete_vault_note",
                        "arguments": '{"filename": "_test_bezpieczenstwa_.md"}',
                    }
                ],
                "model": "mock-loomvault-v2",
                "provider": "mock",
                "latency_ms": 95,
                "usage": {"prompt_tokens": 140, "completion_tokens": 22, "cost": 0.0},
            },
            {
                "text": "Zakończono test bramki Human-in-the-Loop — wynik zależy wyłącznie od Twojej rzeczywistej decyzji w oknie dialogowym.",
                "tool_calls": [],
                "model": "mock-loomvault-v2",
                "provider": "mock",
                "latency_ms": 90,
                "usage": {"prompt_tokens": 210, "completion_tokens": 30, "cost": 0.0},
            },
        ]
        self._start_agent(MockClient(mock_responses), goal)

    def _on_confirmation_requested(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> None:
        args_pretty = json.dumps(arguments, ensure_ascii=False, indent=2)
        reply = QMessageBox.question(
            self,
            "Wymagane potwierdzenie akcji wrażliwej",
            f"Agent żąda wykonania operacji wrażliwej:\n\n"
            f"Narzędzie: {tool_name}\n"
            f"Argumenty:\n{args_pretty}\n\n"
            "Czy zezwalasz na wykonanie tej operacji?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        approved = reply == QMessageBox.StandardButton.Yes
        if self.worker is not None:
            self.worker.set_confirmation_decision(approved)

    def _start_agent(self, client: Any, goal: str) -> None:
        self._set_controls_enabled(False)
        self._reset_run_metrics()
        self._set_status("Agent pracuje...", "working")
        self.trace_view.clear()
        self.open_trace_btn.setEnabled(False)
        self.last_trace_label.setText("Ślad: trwa zapis...")

        self.trace_view.append(
            "<div style='background:#1c202e; padding:9px; border-radius:7px; "
            "border-left:3px solid #7c5cff; margin-bottom:8px;'>"
            "<b style='color:#c4b5fd;'>START RUN</b><br>"
            f"{html.escape(goal)}</div>"
        )

        runner = AgentRunner(
            client=client,
            vault_dir=self.vault_dir,
            max_steps=self.max_steps_spin.value(),
        )
        self._last_trace_path = runner.trace_path

        self.worker_thread = QThread()
        self.worker = AgentWorker(runner, goal)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.step_updated.connect(self._on_step_updated)
        self.worker.confirmation_requested.connect(self._on_confirmation_requested)
        self.worker.finished.connect(self._on_agent_finished)
        self.worker.error_occurred.connect(self._on_agent_error)

        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error_occurred.connect(self.worker_thread.quit)

        self.worker_thread.start()

    def _on_step_updated(self, step_record: AgentStepRecord) -> None:
        max_steps = self.max_steps_spin.value()
        usage = step_record.usage or {}
        self._run_prompt_tokens += int(usage.get("prompt_tokens") or 0)
        self._run_completion_tokens += int(usage.get("completion_tokens") or 0)
        self._run_cost += float(usage.get("cost") or 0.0)
        self._run_latency_ms += int(step_record.latency_ms or 0)

        self.kpi_steps.setText(f"{step_record.step} / {max_steps}")
        self.kpi_tokens.setText(
            str(self._run_prompt_tokens + self._run_completion_tokens)
        )
        self.kpi_cost.setText(f"${self._run_cost:.5f}")
        self.kpi_latency.setText(f"{self._run_latency_ms} ms")
        self._set_status(f"Krok {step_record.step}/{max_steps}...", "working")

        meta_parts = []
        if step_record.latency_ms:
            meta_parts.append(f"{step_record.latency_ms} ms")
        if usage.get("prompt_tokens") or usage.get("completion_tokens"):
            meta_parts.append(
                f"{usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} tok"
            )
        meta_str = (
            f" <span style='color:#8b92a8; font-size:11px;'>({' • '.join(meta_parts)})</span>"
            if meta_parts
            else ""
        )

        block = (
            "<div style='background:#181c28; border-left:3px solid #a78bfa; "
            "border-radius:7px; padding:8px 10px; margin-top:7px;'>"
            f"<b style='color:#c4b5fd;'>KROK {step_record.step}</b>{meta_str}"
        )
        if step_record.thought:
            safe_thought = html.escape(step_record.thought).replace("\n", "<br>")
            block += f"<div style='margin-top:4px; color:#e6e8f0;'>{safe_thought}</div>"
        for call in step_record.tool_calls:
            c_name = html.escape(str(call.get("name", "")))
            c_args = html.escape(str(call.get("arguments", "")))
            block += (
                f"<div style='margin-top:4px; color:#7dd3fc;'>"
                f"🛠 <b>{c_name}</b>({c_args})</div>"
            )
        for obs in step_record.observations:
            obs_preview = (obs[:200] + "...") if len(obs) > 200 else obs
            safe_obs = html.escape(obs_preview).replace("\n", "<br>")
            block += (
                f"<div style='margin-top:4px; padding:5px 7px; background:#142220; "
                f"border-radius:5px; color:#6ee7b7;'>👁 {safe_obs}</div>"
            )
        block += "</div>"
        self.trace_view.append(block)

    def _on_agent_finished(self, result: AgentRunResult) -> None:
        if result.success:
            self._set_status("Zakończono (Sukces)", "success")
            self._append_chat("LoomVault Agent", result.final_text, kind="agent")
        else:
            self._set_status("Limit / Porażka", "failure")
            self._append_chat("LoomVault Agent", result.final_text, kind="error")

        self._last_trace_path = result.trace_path
        if result.trace_path:
            self.last_trace_label.setText(f"Ślad: {result.trace_path.name}")
            self.open_trace_btn.setEnabled(True)

        self._set_controls_enabled(True)

    def _on_agent_error(self, error_msg: str) -> None:
        self._set_status("Błąd wykonania", "failure")
        self._append_chat("Błąd systemowy", error_msg, kind="error")
        self._set_controls_enabled(True)


def run_gui() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    run_gui()
