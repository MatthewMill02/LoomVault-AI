"""Nowy ujednolicony interfejs Workbench v3 dla LoomVault AI (PySide6).

Układ:
- Pozioma nawigacja na górze: Czat i Agent | Historia śladów | Silnik i Ustawienia
- Lewa kolumna: dynamiczne drzewo baz wiedzy (PPM CRUD, 2x klik edytor, podświetlanie)
- Środkowa kolumna: jedno okno czatu (Agent + RAG + VLM z opcjonalnym obrazem)
- Prawa kolumna: inspektor wykonania na żywo + karta AKTYWNY SILNIK na dole
"""

import html
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEvent,
    QObject,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import QKeyEvent, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_project.agent import (
    MAX_STEPS_DEFAULT,
    AgentRunner,
    AgentRunResult,
    AgentStepRecord,
)
from agent_project.config import DEFAULT_VAULTS_ROOT, load_config, save_config
from agent_project.file_extract import (
    extract_document_text,
    is_document_file,
    is_image_file,
    is_supported_attachment,
)
from agent_project.llm import (
    GEMINI_DEFAULT_MODELS,
    OPENROUTER_DEFAULT_MODELS,
    GeminiClient,
    LocalGGUFClient,
    LocalOpenAIClient,
    MockClient,
    OpenRouterClient,
    get_available_local_models,
    get_configured_gemini_model,
    get_configured_openrouter_model,
    get_gemini_key_status,
    get_openrouter_key_status,
)
from agent_project.rag import FastEmbedder, VaultIndex
from agent_project.rag_graph import run_rag_workflow
from agent_project.router import ROUTE_LABELS, route_universal_request
from agent_project.ui.add_notes_dialog import AddNotesToBaseDialog
from agent_project.ui.autocomplete import (
    VaultAutoLineEdit,
    extract_clipboard_image_path,
)
from agent_project.ui.chat_view import ChatViewWidget
from agent_project.ui.cloud_model_dialog import AddCloudModelDialog
from agent_project.ui.icon_utils import icon_size, svg_html_img, svg_icon
from agent_project.ui.mcp_page import McpServerPage
from agent_project.ui.model_dialog import ModelManagerDialog
from agent_project.ui.rich_text import (
    apply_rich_document_css,
    code_pill,
    format_json_inline,
    render_rich_markdown,
)
from agent_project.ui.theme import DARK_THEME_QSS
from agent_project.ui.trace_utils import list_trace_files, parse_trace_file
from agent_project.ui.vault_tree import VaultTreePanel
from agent_project.vision_agent import VisualRunResult, run_visual_agent_loop

PAGE_CHAT = 0
PAGE_TRACES = 1
PAGE_MCP = 2
PAGE_ENGINE = 3

MODE_AGENT = "agent"  # Uniwersalny router (Agent -> Tworzenie / RAG / VLM)
MODE_CREATE = "create"  # Poprzedni tryb agenta z 6 narzędziami
MODE_RAG = "rag"
MODE_VLM = "vlm"
_STEP_PHASE_RE = re.compile(r"\bkrok\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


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


def _lerp_hex(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    r = round(c1[0] + (c2[0] - c1[0]) * t)
    g = round(c1[1] + (c2[1] - c1[1]) * t)
    b = round(c1[2] + (c2[2] - c1[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def _copy_vault_recursive(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        if any(part.startswith(".") for part in rel.parts):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)


# ----------------------------------------------------------------------
# Wątki robocze (Agent / RAG / VLM)
# ----------------------------------------------------------------------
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
    """Wątek roboczy dla grafu stanów LangGraph + FastEmbed."""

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
        min_score: float = 0.62,
        trace_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.question = question
        self.vault_dir = vault_dir
        self.cached_index = cached_index
        self.client = client
        self.min_score = min_score
        self.trace_path = trace_path

    def run(self) -> None:
        try:
            index = self.cached_index
            if index is None:
                self.phase_updated.emit(
                    "RAG: budowanie indeksu FastEmbed z baz wiedzy..."
                )
                index = VaultIndex.build_from_vault(
                    vault_dir=self.vault_dir,
                    embedder=FastEmbedder(),
                )
            state = run_rag_workflow(
                question=self.question,
                index=index,
                client=self.client,
                vault_dir=self.vault_dir,
                trace_path=self.trace_path,
                top_k=3,
                min_score=self.min_score,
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
                    _copy_vault_recursive(self.vault_dir, sandbox)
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


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LoomVault AI — Personal Note Manager")
        self.resize(1380, 840)
        self.setMinimumSize(1060, 680)
        self.setStyleSheet(DARK_THEME_QSS)

        self.config = load_config()
        self.vault_dir = self.config.resolved_vaults_root()
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.inbox_dir = Path("data/inbox").resolve()
        self.models_dir = Path("models").resolve()
        self.traces_dir = Path("traces").resolve()

        self.worker_thread: QThread | None = None
        self.worker: Any = None
        self._clients_cache: dict[str, Any] = {}
        self._cached_rag_index: VaultIndex | None = None
        self._openrouter_models: list[str] = self._initial_openrouter_models()
        self._gemini_models: list[str] = self._initial_gemini_models()
        local_models = get_available_local_models(self.models_dir)
        self._active_gguf_path: str = str(local_models[0]) if local_models else ""
        if local_models:
            self._active_provider = "gguf"
        elif get_gemini_key_status()[0]:
            self._active_provider = "gemini"
        elif get_openrouter_key_status()[0]:
            self._active_provider = "openrouter"
        else:
            self._active_provider = "local_server"
        self._active_cloud_provider: str = (
            "gemini" if get_gemini_key_status()[0] else "openrouter"
        )
        self._active_cloud_model: str = (
            get_configured_gemini_model()
            if self._active_cloud_provider == "gemini"
            else get_configured_openrouter_model()
        )
        self._server_url: str = "http://localhost:11434/v1"
        self._server_model: str = "gemma"
        self._merge_custom_cloud_models()

        self._active_mode = MODE_AGENT
        self._attached_image_path: Path | None = None
        self._attached_doc_path: Path | None = None
        self._last_sent_attachment: Path | None = None

        self._run_prompt_tokens = 0
        self._run_completion_tokens = 0
        self._run_cost = 0.0
        self._run_latency_ms = 0
        self._run_started_perf: float | None = None
        self._streamed_steps_count = 0
        self._last_trace_path: Path | None = None
        self._current_trace_path: Path | None = None
        self._is_running = False
        self._pulse_phase = 0.0
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(80)
        self._pulse_timer.timeout.connect(self._tick_pulse_animation)

        self._setup_ui()
        self._refresh_local_models()
        self._refresh_traces_list()
        self._refresh_engine_displays()
        self._show_welcome_message()
        self._switch_page(PAGE_CHAT)

    def _initial_openrouter_models(self) -> list[str]:
        candidates = [get_configured_openrouter_model()] + [
            model_id for model_id, _ in OPENROUTER_DEFAULT_MODELS
        ]
        unique: list[str] = []
        for m in candidates:
            if m and m not in unique:
                unique.append(m)
        return unique

    def _initial_gemini_models(self) -> list[str]:
        candidates = [get_configured_gemini_model()] + [
            model_id for model_id, _ in GEMINI_DEFAULT_MODELS
        ]
        unique: list[str] = []
        for m in candidates:
            if m and m not in unique:
                unique.append(m)
        return unique

    # ------------------------------------------------------------------
    # Główny układ: Górna pozioma nawigacja + 3 widoki
    # ------------------------------------------------------------------
    def _setup_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_top_nav_bar())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._build_chat_page())
        self.pages.addWidget(self._build_traces_page())
        self.mcp_page = McpServerPage(vault_dir=self.vault_dir, parent=self)
        self.mcp_page.vault_changed.connect(self._on_vault_contents_changed)
        self.pages.addWidget(self.mcp_page)
        self.pages.addWidget(self._build_engine_page())
        root_layout.addWidget(self.pages, stretch=1)

    def _build_top_nav_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topHeader")
        bar.setFixedHeight(58)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(12)

        # Logo / nazwa aplikacji po lewej
        brand_row = QHBoxLayout()
        brand_row.setSpacing(8)
        brand_icon = QLabel()
        brand_icon.setPixmap(svg_icon("sparkles", "#a78bfa", 18).pixmap(18, 18))
        brand_row.addWidget(brand_icon)

        brand = QLabel("LoomVault AI")
        brand.setObjectName("brandTitle")
        brand.setStyleSheet("font-size: 16px; font-weight: 700; color: #f4f5f9;")
        brand_row.addWidget(brand)
        layout.addLayout(brand_row)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color: #2a3042; background-color: #2a3042; max-width: 1px;")
        layout.addWidget(sep)

        # Poziome zakładki nawigacji (4 główne ekrany)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        nav_items = [
            ("message-square", "#c4b5fd", "Czat i Agent"),
            ("scroll-text", "#d8ccff", "Historia śladów"),
            ("plug", "#7dd3fc", "Serwer MCP"),
            ("settings", "#b4bad0", "Silnik i Ustawienia"),
        ]
        self.nav_buttons: list[QPushButton] = []
        for idx, (ico_name, ico_color, label) in enumerate(nav_items):
            btn = QPushButton(label)
            btn.setIcon(svg_icon(ico_name, ico_color, 15))
            btn.setIconSize(icon_size(15))
            btn.setProperty("class", "topNavBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            layout.addWidget(btn)

        layout.addStretch(1)
        return bar

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if 0 <= index < len(self.nav_buttons):
            self.nav_buttons[index].setChecked(True)
        if index == PAGE_CHAT:
            self.vault_tree.refresh()
        elif index == PAGE_TRACES:
            self._refresh_traces_list()
        elif index == PAGE_MCP:
            self.mcp_page.set_directories(self.vault_dir)
        elif index == PAGE_ENGINE:
            self._refresh_all_models_list()
            self._refresh_vaults_root_label()

    # ------------------------------------------------------------------
    # Strona 0: Ujednolicony Czat i Agent (3 kolumny)
    # ------------------------------------------------------------------
    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # --- LEWA KOLUMNA: pełnowysokościowe dynamiczne drzewo baz wiedzy ---
        self.vault_tree = VaultTreePanel(
            vaults_root=self.vault_dir,
            inbox_dir=self.inbox_dir,
            parent=self,
        )
        self.vault_tree.vault_changed.connect(self._on_vault_contents_changed)
        self.vault_tree.add_notes_requested.connect(self._on_add_notes_to_base)
        splitter.addWidget(self.vault_tree)

        # --- ŚRODKOWA KOLUMNA: jeden zunifikowany czat (Agent + RAG + VLM) ---
        chat_card = QWidget()
        chat_layout = QVBoxLayout(chat_card)
        chat_layout.setContentsMargins(20, 14, 20, 14)
        chat_layout.setSpacing(11)

        chat_header = QHBoxLayout()
        lbl = QLabel("Rozmowa z agentem")
        lbl.setProperty("class", "sectionTitle")
        chat_header.addWidget(lbl)

        self.active_mode_pill = QLabel("Tryb: Agent (Auto)")
        self.active_mode_pill.setStyleSheet(
            _badge_style("#c4b5fd", "#272047", "#5b44a6")
        )
        self.active_mode_pill.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        chat_header.addWidget(self.active_mode_pill)
        chat_header.addStretch()

        self.clear_chat_btn = QPushButton("Wyczyść czat")
        self.clear_chat_btn.setProperty("class", "chip")
        self.clear_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_chat_btn.clicked.connect(self._clear_chat)
        chat_header.addWidget(self.clear_chat_btn)
        chat_layout.addLayout(chat_header)

        self.chat_history = ChatViewWidget(
            parent=self,
            note_resolver=self._known_note_tokens,
        )
        self.chat_history.installEventFilter(self)
        self.chat_history.source_clicked.connect(
            lambda src: self.vault_tree.set_active_paths(
                analyzing=set(), final_sources={src}
            )
        )
        self.chat_history.file_dropped.connect(self._attach_file)
        chat_layout.addWidget(self.chat_history, stretch=1)

        # Zwinięty panel szybkich scenariuszy (domyślnie ukryty, żeby nie zaśmiecał czatu)
        self.scenarios_container = QFrame()
        self.scenarios_container.setProperty("class", "subCard")
        sc_layout = QVBoxLayout(self.scenarios_container)
        sc_layout.setContentsMargins(10, 8, 10, 8)
        sc_layout.setSpacing(6)

        chips_row_1 = QHBoxLayout()
        chips_row_1.setSpacing(6)
        self.scenario_success_btn = self._make_chip(
            "Sukces (Mock)", "play", "#34d399", self._run_predefined_success
        )
        self.scenario_fail_btn = self._make_chip(
            "Porażka (Mock)",
            "ban",
            "#fca5a5",
            self._run_predefined_failure,
            danger=True,
        )
        self.scenario_adapt_btn = self._make_chip(
            "Adaptacja (Etap 2)", "wrench", "#7dd3fc", self._run_tools_adapt_demo
        )
        self.scenario_sensitive_btn = self._make_chip(
            "Usuń (zgoda)", "shield", "#fca5a5", self._run_sensitive_demo, danger=True
        )
        for btn in (
            self.scenario_success_btn,
            self.scenario_fail_btn,
            self.scenario_adapt_btn,
            self.scenario_sensitive_btn,
        ):
            chips_row_1.addWidget(btn)
        chips_row_1.addStretch()
        sc_layout.addLayout(chips_row_1)

        chips_row_2 = QHBoxLayout()
        chips_row_2.setSpacing(6)
        self.scenario_rag_cite_btn = self._make_chip(
            "RAG: Cytowania", "book-open", "#7dd3fc", self._run_rag_cited_demo
        )
        self.scenario_rag_abstain_btn = self._make_chip(
            "RAG: Abstain", "help-circle", "#fcd34d", self._run_rag_abstain_demo
        )
        self.scenario_vlm_ok_btn = self._make_chip(
            "VLM: Slajd MCP", "eye", "#6ee7b7", self._run_vlm_slide_demo
        )
        self.scenario_vlm_inj_btn = self._make_chip(
            "VLM: Injection",
            "shield",
            "#fca5a5",
            self._run_vlm_injection_demo,
            danger=True,
        )
        for btn in (
            self.scenario_rag_cite_btn,
            self.scenario_rag_abstain_btn,
            self.scenario_vlm_ok_btn,
            self.scenario_vlm_inj_btn,
        ):
            chips_row_2.addWidget(btn)
        chips_row_2.addStretch()
        sc_layout.addLayout(chips_row_2)
        self.scenarios_container.setVisible(False)
        chat_layout.addWidget(self.scenarios_container)

        # Pasek załączonego obrazu (widoczny tylko gdy wybrano slajd/zdjęcie)
        self.attachment_strip = QFrame()
        self.attachment_strip.setProperty("class", "subCard")
        att_layout = QHBoxLayout(self.attachment_strip)
        att_layout.setContentsMargins(8, 5, 8, 5)
        att_layout.setSpacing(8)
        self.attachment_thumb = QLabel()
        self.attachment_thumb.setFixedSize(44, 30)
        self.attachment_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.attachment_thumb.setStyleSheet(
            "border: 1px solid #353b4d; border-radius: 4px; background: #101218;"
        )
        att_layout.addWidget(self.attachment_thumb)
        self.attachment_label = QLabel("")
        self.attachment_label.setStyleSheet("font-size: 12px; color: #cbd5e1;")
        att_layout.addWidget(self.attachment_label, 1)
        remove_att_btn = QPushButton("Usuń")
        remove_att_btn.setProperty("class", "chip")
        remove_att_btn.clicked.connect(self._clear_attached_image)
        att_layout.addWidget(remove_att_btn)
        self.attachment_strip.setVisible(False)
        chat_layout.addWidget(self.attachment_strip)

        # Pasek wyboru trybu nad polem wpisywania (Agent uniwersalny + 3 wyspecjalizowane)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_buttons: dict[str, QPushButton] = {}
        for key, label, ico, color, tip in (
            (
                MODE_AGENT,
                "Agent",
                "sparkles",
                "#c4b5fd",
                "Tryb uniwersalny: automatycznie wybiera Tworzenie, RAG lub VLM",
            ),
            (
                MODE_CREATE,
                "Tworzenie",
                "wrench",
                "#fcd34d",
                "Pętla narzędziowa: tworzenie, edycja, wyszukiwanie i usuwanie notatek",
            ),
            (
                MODE_RAG,
                "RAG",
                "book-open",
                "#7dd3fc",
                "Graf stanów LangGraph + FastEmbed z cytowaniami i odmową (Abstain)",
            ),
            (
                MODE_VLM,
                "VLM (obraz)",
                "eye",
                "#6ee7b7",
                "Multimodalna analiza obrazu/slajdu z barierami bezpieczeństwa",
            ),
        ):
            m_btn = QPushButton(label)
            m_btn.setIcon(svg_icon(ico, color, 13))
            m_btn.setIconSize(icon_size(13))
            m_btn.setProperty("class", "modeBtn")
            m_btn.setToolTip(tip)
            m_btn.setCheckable(True)
            m_btn.setChecked(key == MODE_AGENT)
            m_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            m_btn.clicked.connect(lambda _c, k=key: self._set_mode(k))
            self.mode_group.addButton(m_btn)
            self.mode_buttons[key] = m_btn
            mode_row.addWidget(m_btn)

        mode_row.addStretch()

        self.toggle_scenarios_btn = QPushButton("Scenariusze testowe")
        self.toggle_scenarios_btn.setIcon(svg_icon("flask-conical", "#c4b5fd", 13))
        self.toggle_scenarios_btn.setIconSize(icon_size(13))
        self.toggle_scenarios_btn.setProperty("class", "modeBtn")
        self.toggle_scenarios_btn.setCheckable(True)
        self.toggle_scenarios_btn.setChecked(False)
        self.toggle_scenarios_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_scenarios_btn.setToolTip(
            "Pokaż lub ukryj gotowe scenariusze testowe (Etap 1–4)"
        )
        self.toggle_scenarios_btn.toggled.connect(self._toggle_scenarios_panel)
        mode_row.addWidget(self.toggle_scenarios_btn)

        self.attach_img_btn = QPushButton("Załącz plik...")
        self.attach_img_btn.setIcon(svg_icon("scroll-text", "#9ec5fe", 13))
        self.attach_img_btn.setIconSize(icon_size(13))
        self.attach_img_btn.setProperty("class", "chip")
        self.attach_img_btn.setToolTip(
            "Załącz plik z dysku (.txt, .md, .pdf, .docx, .png, .jpg, .jpeg, .webp) — możesz też przeciągnąć z Eksploratora"
        )
        self.attach_img_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.attach_img_btn.clicked.connect(self._pick_image_attachment)
        mode_row.addWidget(self.attach_img_btn)
        chat_layout.addLayout(mode_row)

        # Composer: pole z autouzupełnianiem + Wyślij
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.goal_input = VaultAutoLineEdit(
            data_dir=Path("data").resolve(),
            vaults_root=self.vault_dir,
            parent=self,
        )
        self.goal_input.setPlaceholderText("Zadaj pytanie, wklej notatki...")
        self.goal_input.setMinimumHeight(40)
        self.goal_input.image_pasted.connect(self._on_image_pasted)
        self.goal_input.file_dropped.connect(self._attach_file)
        self.goal_input.returnPressed.connect(self._send_goal)
        self.chat_history.note_dropped.connect(self.goal_input.insert_note_reference)
        input_row.addWidget(self.goal_input, stretch=1)

        self.send_btn = QPushButton("Wyślij")
        self.send_btn.setIcon(svg_icon("send", "#ffffff", 15))
        self.send_btn.setIconSize(icon_size(15))
        self.send_btn.setMinimumHeight(40)
        self.send_btn.setMinimumWidth(142)
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self._send_goal)
        input_row.addWidget(self.send_btn)

        chat_layout.addLayout(input_row)
        splitter.addWidget(chat_card)

        # --- PRAWA KOLUMNA: Inspektor na górze + AKTYWNY SILNIK na dole ---
        right_col = QWidget()
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(20, 14, 16, 14)
        right_layout.setSpacing(13)

        inspector_card = QWidget()
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(0, 0, 0, 0)
        insp_layout.setSpacing(11)

        insp_title = QLabel("Inspektor wykonania na żywo")
        insp_title.setProperty("class", "sectionTitle")
        insp_layout.addWidget(insp_title)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_steps = self._create_kpi_card(kpi_row, "KROKI", "0 / 12")
        self.kpi_tokens = self._create_kpi_card(kpi_row, "TOKENY", "0")
        self.kpi_cost = self._create_kpi_card(kpi_row, "KOSZT", "$0.0000")
        self.kpi_latency = self._create_kpi_card(kpi_row, "CZAS", "0 ms")
        insp_layout.addLayout(kpi_row)

        process_box = QFrame()
        process_box.setProperty("class", "subCard")
        p_layout = QVBoxLayout(process_box)
        p_layout.setContentsMargins(10, 8, 10, 10)
        p_layout.setSpacing(6)
        self.live_phase_label = QLabel("Aktualny proces: bezczynny (gotowy)")
        self.live_phase_label.setWordWrap(True)
        self.live_phase_label.setStyleSheet(
            "font-size: 12px; color: #c4b5fd; font-weight: 600;"
        )
        p_layout.addWidget(self.live_phase_label)

        self.live_progress = QProgressBar()
        self.live_progress.setRange(0, 100)
        self.live_progress.setValue(0)
        self.live_progress.setTextVisible(False)
        self.live_progress.setFixedHeight(8)
        self.live_progress.setStyleSheet(
            "QProgressBar { background-color: #12151d; border: 1px solid #2b3146; "
            "border-radius: 4px; min-height: 6px; max-height: 8px; } "
            "QProgressBar::chunk { background-color: #7c5cff; border-radius: 3px; }"
        )
        p_layout.addWidget(self.live_progress)
        insp_layout.addWidget(process_box)

        self.trace_view = ChatViewWidget(
            parent=self,
            note_resolver=self._known_note_tokens,
        )
        self.trace_view.source_clicked.connect(
            lambda src: self.vault_tree.set_active_paths(
                analyzing=set(), final_sources={src}
            )
        )
        self.trace_view.set_welcome_html(
            "<div style='color:#8d919e; line-height:1.55;'>"
            "Tutaj pojawią się kroki agenta, decyzje grafu RAG, "
            "kontrole bezpieczeństwa VLM oraz zapis śladu "
            f"{code_pill('traces/*.jsonl')}.</div>"
        )
        insp_layout.addWidget(self.trace_view, stretch=1)

        footer_row = QHBoxLayout()
        self.last_trace_label = QLabel("Ślad: brak uruchomienia")
        self.last_trace_label.setProperty("class", "muted")
        footer_row.addWidget(self.last_trace_label, stretch=1)

        self.open_trace_btn = QPushButton("Otwórz w Historii")
        self.open_trace_btn.setProperty("class", "secondary")
        self.open_trace_btn.setEnabled(False)
        self.open_trace_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_trace_btn.clicked.connect(self._open_last_trace_in_history)
        footer_row.addWidget(self.open_trace_btn)
        insp_layout.addLayout(footer_row)
        right_layout.addWidget(inspector_card, stretch=1)

        # Karta AKTYWNY SILNIK przeniesiona z lewego dołu na prawy dół
        engine_card = QFrame()
        engine_card.setProperty("class", "card")
        e_layout = QVBoxLayout(engine_card)
        e_layout.setContentsMargins(14, 11, 14, 11)
        e_layout.setSpacing(6)

        e_header = QHBoxLayout()
        e_header.setSpacing(6)
        e_title = QLabel("AKTYWNY SILNIK")
        e_title.setProperty("class", "kpiLabel")
        e_header.addWidget(e_title)
        e_header.addStretch()

        self.status_pill = QLabel("Gotowy")
        self.status_pill.setStyleSheet(_badge_style("#34d399", "#132a24", "#1f5948"))
        self.status_pill.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        e_header.addWidget(self.status_pill)

        self.sidebar_mode_badge = QLabel("LOCAL GGUF")
        self.sidebar_mode_badge.setStyleSheet(
            _badge_style("#6ee7b7", "#142c24", "#245c49")
        )
        self.sidebar_mode_badge.setSizePolicy(
            QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed
        )
        e_header.addWidget(self.sidebar_mode_badge)
        e_layout.addLayout(e_header)

        self.sidebar_model_label = QLabel("Ładowanie modelu...")
        self.sidebar_model_label.setWordWrap(True)
        self.sidebar_model_label.setStyleSheet(
            "font-size: 13px; font-weight: 700; color: #f4f5f9;"
        )
        e_layout.addWidget(self.sidebar_model_label)

        bottom_row = QHBoxLayout()
        self.sidebar_key_label = QLabel("Klucz .env: —")
        self.sidebar_key_label.setStyleSheet("font-size: 11px;")
        bottom_row.addWidget(self.sidebar_key_label, 1)

        self.change_engine_btn = QPushButton("Zmień silnik")
        self.change_engine_btn.setProperty("class", "secondary")
        self.change_engine_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.change_engine_btn.clicked.connect(self._show_quick_engine_menu)
        bottom_row.addWidget(self.change_engine_btn)
        e_layout.addLayout(bottom_row)

        right_layout.addWidget(engine_card)
        splitter.addWidget(right_col)

        splitter.setStretchFactor(0, 30)
        splitter.setStretchFactor(1, 48)
        splitter.setStretchFactor(2, 22)
        splitter.setSizes([405, 650, 300])
        layout.addWidget(splitter)
        return page

    def _make_chip(
        self,
        text: str,
        icon_name: str,
        icon_color: str,
        callback,
        *,
        danger: bool = False,
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setIcon(svg_icon(icon_name, icon_color, 13))
        btn.setIconSize(icon_size(13))
        btn.setProperty("class", "dangerChip" if danger else "chip")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(callback)
        return btn

    def _create_kpi_card(
        self, parent_layout: QHBoxLayout, label: str, initial: str
    ) -> QLabel:
        card = QFrame()
        card.setProperty("class", "kpiCard")
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(8, 6, 8, 6)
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
    # Tryb czatu i załącznik obrazu
    # ------------------------------------------------------------------
    def _set_mode(self, mode: str) -> None:
        self._active_mode = mode
        btn = self.mode_buttons.get(mode)
        if btn is not None:
            btn.setChecked(True)
        labels = {
            MODE_AGENT: ("Tryb: Agent (Auto)", "#c4b5fd", "#272047", "#5b44a6"),
            MODE_CREATE: ("Tryb: Tworzenie", "#fcd34d", "#332813", "#6b501e"),
            MODE_RAG: ("Tryb: RAG (LangGraph)", "#7dd3fc", "#152b3b", "#2a5d7c"),
            MODE_VLM: ("Tryb: VLM (Obraz)", "#6ee7b7", "#142c24", "#245c49"),
        }
        txt, fg, bg, border = labels.get(mode, labels[MODE_AGENT])
        self.active_mode_pill.setText(txt)
        self.active_mode_pill.setStyleSheet(_badge_style(fg, bg, border))
        self._refresh_engine_displays()

    def _pick_image_attachment(self) -> None:
        start_dir = str(Path("data").resolve())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Wybierz plik do załączenia",
            start_dir,
            "Obsługiwane pliki (*.txt *.md *.markdown *.docx *.pdf *.png *.jpg *.jpeg *.webp *.bmp);;"
            "Dokumenty (*.txt *.md *.markdown *.docx *.pdf);;"
            "Obrazy (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not file_path:
            return
        self._attach_file(Path(file_path))

    def _attach_file(self, path: Path) -> None:
        if self._is_running or not is_supported_attachment(path):
            return
        if is_image_file(path):
            self._set_attached_image(path)
            self.live_phase_label.setText(
                f"Aktualny proces: załączono obraz ({path.name})"
            )
            return
        if is_document_file(path):
            self._set_attached_document(path)
            self.live_phase_label.setText(
                f"Aktualny proces: załączono plik ({path.name})"
            )

    def _on_image_pasted(self, path: Path) -> None:
        if self._is_running:
            return
        self._set_attached_image(path)
        self.live_phase_label.setText(
            f"Aktualny proces: wklejono obraz ze schowka ({path.name})"
        )

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if (
            obj is getattr(self, "chat_history", None)
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.matches(QKeySequence.StandardKey.Paste)
            and not self._is_running
        ):
            image_path = extract_clipboard_image_path()
            if image_path is not None:
                self._on_image_pasted(image_path)
                return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.matches(QKeySequence.StandardKey.Paste)
            and self.pages.currentIndex() == PAGE_CHAT
            and not self._is_running
        ):
            image_path = extract_clipboard_image_path()
            if image_path is not None:
                self._on_image_pasted(image_path)
                return
        super().keyPressEvent(event)

    def _set_attached_image(self, path: Path) -> None:
        self._attached_doc_path = None
        self._attached_image_path = path
        pm = QPixmap(str(path))
        size_hint = ""
        if not pm.isNull():
            size_hint = f"  ({pm.width()}×{pm.height()})"
            self.attachment_thumb.setPixmap(
                pm.scaled(
                    42,
                    28,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self.attachment_label.setText(f"Załączony obraz: {path.name}{size_hint}")
        self.attachment_label.setToolTip(str(path))
        self.attachment_strip.setVisible(True)
        # W trybie uniwersalnym 'Agent' zostajemy w nim — sam wybierze ścieżkę VLM
        if self._active_mode != MODE_AGENT:
            self._set_mode(MODE_VLM)

    def _set_attached_document(self, path: Path) -> None:
        self._attached_image_path = None
        self._attached_doc_path = path
        size_bytes = path.stat().st_size if path.exists() else 0
        size_hint = (
            f"  ({size_bytes / 1024:.1f} KB)"
            if size_bytes >= 1024
            else f"  ({size_bytes} B)"
        )
        self.attachment_thumb.setPixmap(
            svg_icon("scroll-text", "#9ec5fe", 22).pixmap(22, 22)
        )
        self.attachment_label.setText(f"Załączony plik: {path.name}{size_hint}")
        self.attachment_label.setToolTip(str(path))
        self.attachment_strip.setVisible(True)
        if self._active_mode == MODE_VLM:
            self._set_mode(MODE_AGENT)

    def _clear_attached_image(self) -> None:
        self._attached_image_path = None
        self._attached_doc_path = None
        self.attachment_thumb.clear()
        self.attachment_strip.setVisible(False)
        if self._active_mode == MODE_VLM:
            self._set_mode(MODE_AGENT)

    def _restore_last_attachment(self) -> None:
        """Przywraca ostatnio wysłany załącznik, gdy wykonanie zakończy się błędem."""
        path = self._last_sent_attachment
        self._last_sent_attachment = None
        if (
            path is None
            or not path.exists()
            or self._attached_image_path is not None
            or self._attached_doc_path is not None
        ):
            return
        if is_image_file(path):
            self._set_attached_image(path)
        elif is_document_file(path):
            self._set_attached_document(path)

    # ------------------------------------------------------------------
    # Strona 1: Historia śladów (traces/*.jsonl)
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

        refresh_btn = QPushButton("Odśwież")
        refresh_btn.setIcon(svg_icon("refresh-cw", "#dbe0ee", 14))
        refresh_btn.setIconSize(icon_size(14))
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

        self.trace_detail_stack = QStackedWidget()
        self.trace_pretty_view = ChatViewWidget(parent=self)
        self.trace_detail_stack.addWidget(self.trace_pretty_view)

        self.trace_detail_view = QTextEdit()
        self.trace_detail_view.setReadOnly(True)
        apply_rich_document_css(self.trace_detail_view)
        self.trace_detail_stack.addWidget(self.trace_detail_view)
        right_layout.addWidget(self.trace_detail_stack, stretch=1)

        splitter.addWidget(right_card)
        splitter.setSizes([330, 710])
        layout.addWidget(splitter)
        return page

    # ------------------------------------------------------------------
    # Strona 2: Silnik i Ustawienia (3 wyraźne sekcje)
    # ------------------------------------------------------------------
    def _build_engine_page(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(20, 18, 20, 20)
        layout.setSpacing(16)

        # === SEKCJA 1: Lokalizacja bazy (prosto i czysto, bez dodatkowych opisów) ===
        vaults_card = QFrame()
        vaults_card.setProperty("class", "card")
        v_layout = QVBoxLayout(vaults_card)
        v_layout.setContentsMargins(16, 14, 16, 14)
        v_layout.setSpacing(10)

        v_header = QHBoxLayout()
        v_ico = QLabel()
        v_ico.setPixmap(svg_icon("folder", "#fcd34d", 16).pixmap(16, 16))
        v_header.addWidget(v_ico)
        v_title = QLabel("Lokalizacja bazy")
        v_title.setProperty("class", "sectionTitle")
        v_header.addWidget(v_title, 1)
        v_layout.addLayout(v_header)

        v_row = QHBoxLayout()
        v_row.setSpacing(8)
        self.vaults_root_input = QLineEdit(str(self.vault_dir))
        self.vaults_root_input.setReadOnly(True)
        v_row.addWidget(self.vaults_root_input, stretch=1)

        pick_vaults_btn = QPushButton("Wybierz folder...")
        pick_vaults_btn.setIcon(svg_icon("folder", "#ffffff", 14))
        pick_vaults_btn.setIconSize(icon_size(14))
        pick_vaults_btn.clicked.connect(self._choose_vaults_root)
        v_row.addWidget(pick_vaults_btn)

        reset_vaults_btn = QPushButton("Domyślny (data/vaults)")
        reset_vaults_btn.setProperty("class", "secondary")
        reset_vaults_btn.clicked.connect(self._reset_vaults_root)
        v_row.addWidget(reset_vaults_btn)
        v_layout.addLayout(v_row)
        layout.addWidget(vaults_card)

        # === SEKCJA 2: Gotowe modele (wszystkie typy razem + '+ Dodaj nowy model...' u góry) ===
        models_card = QFrame()
        models_card.setProperty("class", "card")
        m_layout = QVBoxLayout(models_card)
        m_layout.setContentsMargins(16, 14, 16, 14)
        m_layout.setSpacing(10)

        m_header = QHBoxLayout()
        m_header.setSpacing(8)
        m_ico = QLabel()
        m_ico.setPixmap(svg_icon("sparkles", "#c4b5fd", 16).pixmap(16, 16))
        m_header.addWidget(m_ico)
        m_title = QLabel("Gotowe modele")
        m_title.setProperty("class", "sectionTitle")
        m_header.addWidget(m_title, 1)

        self.add_model_btn = QPushButton("+ Dodaj nowy model...")
        self.add_model_btn.setIcon(svg_icon("sparkles", "#ffffff", 14))
        self.add_model_btn.setIconSize(icon_size(14))
        self.add_model_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.add_model_btn.clicked.connect(self._open_add_model_dialog)
        m_header.addWidget(self.add_model_btn)
        m_layout.addLayout(m_header)

        self.all_models_list = QListWidget()
        self.all_models_list.setMinimumHeight(250)
        self.all_models_list.itemClicked.connect(self._on_model_list_item_clicked)
        m_layout.addWidget(self.all_models_list, 1)

        m_footer = QHBoxLayout()
        m_footer.setSpacing(8)
        refresh_models_btn = QPushButton("Odśwież listę")
        refresh_models_btn.setIcon(svg_icon("refresh-cw", "#dbe0ee", 13))
        refresh_models_btn.setIconSize(icon_size(13))
        refresh_models_btn.setProperty("class", "secondary")
        refresh_models_btn.clicked.connect(self._refresh_all_models_list)
        m_footer.addWidget(refresh_models_btn)

        remove_model_btn = QPushButton("Usuń z listy")
        remove_model_btn.setIcon(svg_icon("trash-2", "#dbe0ee", 13))
        remove_model_btn.setIconSize(icon_size(13))
        remove_model_btn.setProperty("class", "secondary")
        remove_model_btn.clicked.connect(self._remove_selected_model)
        m_footer.addWidget(remove_model_btn)
        m_footer.addStretch()
        m_layout.addLayout(m_footer)
        layout.addWidget(models_card)

        # === SEKCJA 3: Parametry pętli agenta ===
        settings_card = QFrame()
        settings_card.setProperty("class", "card")
        st_layout = QVBoxLayout(settings_card)
        st_layout.setContentsMargins(16, 14, 16, 14)
        st_layout.setSpacing(10)

        st_header = QHBoxLayout()
        st_ico = QLabel()
        st_ico.setPixmap(svg_icon("settings", "#b4bad0", 16).pixmap(16, 16))
        st_header.addWidget(st_ico)
        st_title = QLabel("Parametry pętli agenta")
        st_title.setProperty("class", "sectionTitle")
        st_header.addWidget(st_title, 1)
        st_layout.addLayout(st_header)

        st_row = QHBoxLayout()
        st_row.addWidget(QLabel("Maksymalna liczba kroków modelu na zadanie:"))
        self.max_steps_spin = QSpinBox()
        self.max_steps_spin.setRange(1, 12)
        self.max_steps_spin.setValue(MAX_STEPS_DEFAULT)
        self.max_steps_spin.valueChanged.connect(self._update_steps_kpi_label)
        st_row.addWidget(self.max_steps_spin)
        st_row.addStretch()

        clear_cache_btn = QPushButton("Wyczyść cache klientów")
        clear_cache_btn.setIcon(svg_icon("trash-2", "#dbe0ee", 14))
        clear_cache_btn.setIconSize(icon_size(14))
        clear_cache_btn.setProperty("class", "secondary")
        clear_cache_btn.clicked.connect(self._clear_clients_cache)
        st_row.addWidget(clear_cache_btn)
        st_layout.addLayout(st_row)

        layout.addWidget(settings_card)
        layout.addStretch()

        scroll.setWidget(container)
        self._refresh_all_models_list()
        self._refresh_vaults_root_label()
        return scroll

    def _choose_vaults_root(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Wybierz folder główny baz wiedzy (np. Obsidian)",
            str(self.vault_dir),
        )
        if not selected:
            return
        self._apply_vaults_root(Path(selected))

    def _reset_vaults_root(self) -> None:
        self._apply_vaults_root(DEFAULT_VAULTS_ROOT)

    def _apply_vaults_root(self, new_root: Path) -> None:
        self.config.vaults_root = new_root
        save_config(self.config)
        self.vault_dir = self.config.resolved_vaults_root()
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self._cached_rag_index = None
        self.vault_tree.set_vaults_root(self.vault_dir)
        self.goal_input.set_vaults_root(self.vault_dir)
        if hasattr(self, "mcp_page"):
            self.mcp_page.set_directories(self.vault_dir)
        self._refresh_vaults_root_label()
        self._refresh_engine_displays()
        self._append_chat(
            "System",
            f"Zmieniono folder baz wiedzy na: `{self.vault_dir}`",
            kind="system",
        )

    def _refresh_vaults_root_label(self) -> None:
        if hasattr(self, "vaults_root_input"):
            self.vaults_root_input.setText(str(self.vault_dir))

    def _on_vault_contents_changed(self) -> None:
        self._cached_rag_index = None
        self.goal_input.refresh_suggestions()
        self._refresh_vaults_root_label()

    def _unique_target_path(self, target_dir: Path, filename: str) -> Path:
        candidate = target_dir / filename
        if not candidate.exists():
            return candidate
        stem = Path(filename).stem
        suffix = Path(filename).suffix
        counter = 1
        while True:
            alt = target_dir / f"{stem}_{counter}{suffix}"
            if not alt.exists():
                return alt
            counter += 1

    def _on_add_notes_to_base(self, base_rel: str) -> None:
        if self._is_running:
            QMessageBox.information(
                self,
                "Agent pracuje",
                "Poczekaj na zakończenie bieżącego zadania przed dodaniem kolejnych notatek.",
            )
            return

        if self._selected_provider_key() == "mock":
            QMessageBox.warning(
                self,
                "Wymagany aktywny model AI",
                "Automatyczne segregowanie i dodawanie notatek działa wyłącznie przez "
                "aktywny model AI.\n\n"
                "Wybrany silnik to 'Mock' (deterministyczny test). Zmień silnik na Gemini, "
                "OpenRouter, GGUF lub lokalny serwer i spróbuj ponownie.",
            )
            self._append_chat(
                "System (Dodaj notatki)",
                "Przerwano: automatyczne dodawanie notatek wymaga aktywnego modelu AI "
                "(zmień silnik z **`Mock`** przez przycisk **`Zmień silnik`** lub w zakładce **`Silnik i Ustawienia`**).",
                kind="error",
            )
            return

        dlg = AddNotesToBaseDialog(
            base_name=base_rel,
            inbox_dir=self.inbox_dir,
            ai_available=True,
            parent=self,
        )
        if not dlg.exec() or not dlg.selected_files:
            return

        target_dir = (self.vault_dir / base_rel).resolve()
        if not target_dir.is_relative_to(self.vault_dir.resolve()):
            return
        target_dir.mkdir(parents=True, exist_ok=True)

        copied_images: list[str] = []
        doc_files: list[Path] = []
        for path in dlg.selected_files:
            if is_image_file(path):
                dest = self._unique_target_path(target_dir, path.name)
                shutil.copy2(path, dest)
                copied_images.append(dest.relative_to(self.vault_dir).as_posix())
            elif is_document_file(path):
                doc_files.append(path)

        # Automatyczne przetwarzanie i segregacja wyłącznie przez aktywny model AI
        sections: list[str] = []
        skipped: list[str] = []
        for path in doc_files:
            try:
                text = extract_document_text(path, max_chars=16000)
            except Exception as err:
                skipped.append(f"{path.name} ({err})")
                continue
            if not text.strip():
                skipped.append(f"{path.name} (brak wyodrębnialnego tekstu)")
                continue
            sections.append(
                f"### Plik źródłowy: {path.name}\n\n{text}"
            )

        if copied_images:
            self.vault_tree.refresh()
            self._on_vault_contents_changed()
        if not sections:
            msg_parts = []
            if copied_images:
                msg_parts.append(
                    "Skopiowano obrazy do bazy:\n"
                    + "\n".join(f"- `{rel}`" for rel in copied_images)
                )
            if skipped:
                msg_parts.append(
                    "Pominięto pliki bez tekstu:\n"
                    + "\n".join(f"- `{s}`" for s in skipped)
                )
            self._append_chat(
                "System (import notatek)",
                "\n\n".join(msg_parts) or "Brak treści do dodania.",
                kind="system" if copied_images else "error",
            )
            return

        file_names_md = ", ".join(f"`{p.name}`" for p in doc_files)
        self._append_chat(
            "Użytkownik (Dodaj notatki)",
            f"Automatyczne dodawanie do bazy **`{base_rel}`**: {file_names_md}",
            kind="user",
        )
        client = self._resolve_active_client()
        if client is None:
            return
        auto_goal = (
            f"Dodaj notatki do istniejącej bazy wiedzy (folderu) `{base_rel}/` na podstawie "
            "poniższych plików. Dla każdego pliku utwórz osobną, czytelną notatkę Markdown "
            f"`{base_rel}/<Nazwa_Tematu>.md` używając narzędzia `create_vault_note`. "
            "Zachowaj wszystkie tabele w formacie Markdown oraz wszystkie fakty i pojęcia. "
            "Nie nadpisuj istniejących plików — jeśli plik istnieje, użyj nowej nazwy lub `append_vault_section`.\n\n"
            + "\n\n---\n\n".join(sections)
        )
        self._start_agent(client, auto_goal)

    def _create_provider_card(
        self,
        key: str,
        title: str,
        subtitle: str,
        checked: bool = False,
        icon_name: str | None = None,
        icon_color: str = "#c4b5fd",
    ) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("class", "providerCard")
        card.setProperty("selected", "true" if checked else "false")

        outer = QVBoxLayout(card)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        radio = QRadioButton(title)
        if icon_name:
            radio.setIcon(svg_icon(icon_name, icon_color, 16))
            radio.setIconSize(icon_size(16))
        radio.setChecked(checked)
        radio.setStyleSheet(
            "font-size: 14px; font-weight: 700; color: #f4f5f9; padding-right: 12px;"
        )
        radio.ensurePolished()
        radio.setMinimumWidth(radio.sizeHint().width() + 24)
        radio.toggled.connect(lambda is_on, k=key: self._on_provider_toggled(k, is_on))
        self.provider_group.addButton(radio)
        header_row.addWidget(radio)

        header_row.addStretch(1)
        sub_lbl = QLabel(subtitle)
        sub_lbl.setProperty("class", "muted")
        sub_lbl.setWordWrap(True)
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
        return self._active_provider

    def _merge_custom_cloud_models(self) -> None:
        for item in self.config.custom_cloud_models:
            prov = item.get("provider", "")
            model_id = item.get("model", "")
            if not model_id:
                continue
            if prov == "gemini" and model_id not in self._gemini_models:
                self._gemini_models.append(model_id)
            elif prov == "openrouter" and model_id not in self._openrouter_models:
                self._openrouter_models.append(model_id)

    def _ready_cloud_models(self) -> list[tuple[str, str]]:
        """Zwraca listę (provider, model_id) dla wszystkich dostawców z zapisanym kluczem .env."""
        items: list[tuple[str, str]] = []
        if get_gemini_key_status()[0]:
            for model_id in self._gemini_models:
                items.append(("gemini", model_id))
        if get_openrouter_key_status()[0]:
            for model_id in self._openrouter_models:
                items.append(("openrouter", model_id))
        return items

    def _refresh_all_models_list(self) -> None:
        """Buduje jedną wspólną listę wszystkich gotowych modeli (API, GGUF, lokalny serwer)."""
        if not hasattr(self, "all_models_list"):
            return
        self.all_models_list.clear()

        entries: list[tuple[str, str, str, str, str]] = []
        # (provider, value, label, icon, color)
        for prov, model_id in self._ready_cloud_models():
            if prov == "gemini":
                entries.append(
                    (
                        "gemini",
                        model_id,
                        f"Gemini  •  {model_id}",
                        "sparkles",
                        "#93c5fd",
                    )
                )
            else:
                entries.append(
                    (
                        "openrouter",
                        model_id,
                        f"OpenRouter  •  {model_id}",
                        "cloud",
                        "#7dd3fc",
                    )
                )
        for model_file in get_available_local_models(self.models_dir):
            size_str = _format_size(model_file.stat().st_size)
            entries.append(
                (
                    "gguf",
                    str(model_file),
                    f"GGUF  •  {model_file.name}  ({size_str})",
                    "hard-drive",
                    "#6ee7b7",
                )
            )
        if self._server_model:
            entries.append(
                (
                    "local_server",
                    self._server_model,
                    f"Lokalny serwer  •  {self._server_model}  ({self._server_url})",
                    "plug",
                    "#fcd34d",
                )
            )

        selected_row = -1
        for idx, (prov, val, label, ico_name, ico_color) in enumerate(entries):
            is_active = False
            if (
                prov in {"gemini", "openrouter"}
                and self._active_provider == prov
                and self._active_cloud_model == val
            ):
                is_active = True
            elif (
                prov == "gguf"
                and self._active_provider == "gguf"
                and self._active_gguf_path == val
            ):
                is_active = True
            elif prov == "local_server" and self._active_provider == "local_server":
                is_active = True

            ico = svg_icon(
                "circle-check" if is_active else ico_name,
                "#34d399" if is_active else ico_color,
                15,
            )
            item = QListWidgetItem(ico, label)
            item.setData(Qt.ItemDataRole.UserRole, (prov, val))
            self.all_models_list.addItem(item)
            if is_active:
                selected_row = idx

        if selected_row >= 0:
            self.all_models_list.setCurrentRow(selected_row)
        self._refresh_key_indicator()

    def _on_model_list_item_clicked(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        prov, val = data
        self._switch_quick_engine(prov, val)

    def _open_add_model_dialog(self) -> None:
        dlg = AddCloudModelDialog(
            parent=self,
            default_server_url=self._server_url,
            default_server_model=self._server_model,
        )
        if dlg.exec() != AddCloudModelDialog.DialogCode.Accepted:
            return
        if dlg.open_gguf_manager:
            self._open_model_manager(initial_tab=1)
            return
        if dlg.open_openrouter_catalog:
            self._open_model_manager(initial_tab=0)
            return

        prov = dlg.added_provider
        model_id = dlg.added_model
        if not prov or not model_id:
            return

        if prov == "local_server":
            self._server_url = dlg.added_server_url or self._server_url
            self._server_model = model_id
            for k in [k for k in self._clients_cache if k.startswith("server:")]:
                del self._clients_cache[k]
            self._switch_quick_engine("local_server", model_id)
            self._append_chat(
                "System",
                f"Skonfigurowano lokalny serwer: `{model_id}` (`{self._server_url}`).",
                kind="system",
            )
            return

        for k in [k for k in self._clients_cache if k.startswith(f"{prov}:")]:
            del self._clients_cache[k]
        if prov == "gemini" and model_id not in self._gemini_models:
            self._gemini_models.append(model_id)
        elif prov == "openrouter" and model_id not in self._openrouter_models:
            self._openrouter_models.append(model_id)

        entry = {"provider": prov, "model": model_id}
        if entry not in self.config.custom_cloud_models:
            self.config.custom_cloud_models.append(entry)
            save_config(self.config)

        self._switch_quick_engine(prov, model_id)
        self._append_chat(
            "System",
            f"Dodano i aktywowano model: `{model_id}` ({'Gemini' if prov == 'gemini' else 'OpenRouter'}).",
            kind="system",
        )

    def _remove_selected_model(self) -> None:
        item = self.all_models_list.currentItem()
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        prov, model_id = data
        if prov not in {"gemini", "openrouter"}:
            return
        if (
            prov == "gemini"
            and model_id in self._gemini_models
            and len(self._gemini_models) > 1
        ):
            self._gemini_models.remove(model_id)
        elif (
            prov == "openrouter"
            and model_id in self._openrouter_models
            and len(self._openrouter_models) > 1
        ):
            self._openrouter_models.remove(model_id)
        self.config.custom_cloud_models = [
            e
            for e in self.config.custom_cloud_models
            if not (e.get("provider") == prov and e.get("model") == model_id)
        ]
        save_config(self.config)
        self._refresh_all_models_list()
        self._refresh_engine_displays()

    def _activate_openrouter_model(self, model_id: str) -> None:
        if model_id not in self._openrouter_models:
            self._openrouter_models.append(model_id)
        entry = {"provider": "openrouter", "model": model_id}
        if entry not in self.config.custom_cloud_models:
            self.config.custom_cloud_models.append(entry)
            save_config(self.config)
        self._switch_quick_engine("openrouter", model_id)
        self._append_chat(
            "System",
            f"Aktywowano model OpenRouter: {model_id}",
            kind="system",
        )

    def _refresh_local_models(self) -> None:
        models = get_available_local_models(self.models_dir)
        if models and not self._active_gguf_path:
            self._active_gguf_path = str(models[0])
        self._refresh_all_models_list()
        self._refresh_engine_displays()

    def _refresh_key_indicator(self) -> None:
        if not hasattr(self, "sidebar_key_label"):
            return
        if self._selected_provider_key() == "gemini":
            has_key = get_gemini_key_status()[0]
        else:
            has_key = get_openrouter_key_status()[0] or get_gemini_key_status()[0]
        color = "#34d399" if has_key else "#f87171"
        self.sidebar_key_label.setText(
            "Klucz API: gotowy" if has_key else "Klucz API: brak"
        )
        self.sidebar_key_label.setStyleSheet(
            f"font-size: 11px; color: {color}; font-weight: 600;"
        )

    def _refresh_engine_displays(self) -> None:
        if not hasattr(self, "sidebar_mode_badge"):
            return
        key = self._selected_provider_key()
        if key == "mock":
            badge, fg, bg, border = "MOCK", "#c4b5fd", "#272047", "#5b44a6"
            model_text = "Deterministyczny Test"
        elif key == "openrouter":
            badge, fg, bg, border = "OPENROUTER", "#7dd3fc", "#152b3b", "#2a5d7c"
            model_text = self._active_cloud_model or get_configured_openrouter_model()
        elif key == "gemini":
            badge, fg, bg, border = "GEMINI", "#93c5fd", "#15263f", "#2f5d9c"
            model_text = self._active_cloud_model or get_configured_gemini_model()
        elif key == "gguf":
            badge, fg, bg, border = "LOCAL GGUF", "#6ee7b7", "#142c24", "#245c49"
            model_text = (
                Path(self._active_gguf_path).name
                if self._active_gguf_path
                else "Brak pliku .gguf"
            )
        else:
            badge, fg, bg, border = "LOCAL API", "#fcd34d", "#332813", "#6b501e"
            model_text = self._server_model or "local-model"

        self.sidebar_mode_badge.setText(badge)
        self.sidebar_mode_badge.setStyleSheet(_badge_style(fg, bg, border))
        self.sidebar_model_label.setText(model_text)
        self.sidebar_model_label.setToolTip(model_text)
        self._refresh_key_indicator()

        if self._active_mode == MODE_RAG:
            if key == "mock":
                self.sidebar_mode_badge.setText("RAG OFFLINE")
                self.sidebar_mode_badge.setStyleSheet(
                    _badge_style("#7dd3fc", "#152b3b", "#2a5d7c")
                )
                self.sidebar_model_label.setText("FastEmbed (bge-small-en-v1.5)")
                self.sidebar_model_label.setToolTip(
                    "Lokalny model embeddingów: BAAI/bge-small-en-v1.5 (.cache/fastembed)\n"
                    "Generowanie odpowiedzi: tryb extractive (bez LLM — dosłowne cytaty)"
                )
                if hasattr(self, "sidebar_key_label"):
                    self.sidebar_key_label.setText("Extractive • bez LLM (lokalnie)")
                    self.sidebar_key_label.setStyleSheet(
                        "font-size: 11px; color: #34d399; font-weight: 600;"
                    )
            else:
                self.sidebar_mode_badge.setText(f"RAG + {badge}")
                self.sidebar_model_label.setText(f"{model_text} + FastEmbed")
                self.sidebar_model_label.setToolTip(
                    f"Model LLM: {model_text}\n"
                    "Lokalny model embeddingów: BAAI/bge-small-en-v1.5 (.cache/fastembed)"
                )
                if hasattr(self, "sidebar_key_label"):
                    cur_txt = self.sidebar_key_label.text()
                    self.sidebar_key_label.setText(f"bge-small-en-v1.5 • {cur_txt}")

        self._refresh_vaults_root_label()

    def _build_quick_engine_menu(self) -> QMenu:
        """Buduje menu szybkiego wyboru spośród już skonfigurowanych silników."""
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #191c24;
                border: 1px solid #353a4a;
                border-radius: 8px;
                padding: 5px;
                color: #e6e8f0;
            }
            QMenu::item {
                padding: 7px 14px;
                border-radius: 5px;
                font-size: 12.5px;
            }
            QMenu::item:selected {
                background-color: #312659;
                color: #ffffff;
            }
            QMenu::separator {
                height: 1px;
                background: #2b3146;
                margin: 4px 8px;
            }
            """
        )

        active_key = self._selected_provider_key()

        def _mark(ico: str, color: str, is_active: bool):
            return svg_icon(
                "circle-check" if is_active else ico,
                "#34d399" if is_active else color,
                14,
            )

        # 1. Google Gemini (pokazuj, jeśli klucz API jest w .env)
        has_gem, _ = get_gemini_key_status()
        if has_gem:
            gem_menu = menu.addMenu(
                _mark("sparkles", "#93c5fd", active_key == "gemini"),
                "Google Gemini (API)",
            )
            gem_menu.setStyleSheet(menu.styleSheet())
            for model_id in self._gemini_models:
                is_cur = active_key == "gemini" and self._active_cloud_model == model_id
                act = gem_menu.addAction(
                    _mark("sparkles", "#93c5fd", is_cur),
                    model_id,
                )
                act.triggered.connect(
                    lambda _c=False, m=model_id: self._switch_quick_engine("gemini", m)
                )

        # 3. OpenRouter (pokazuj, jeśli klucz API jest w .env)
        has_or, _ = get_openrouter_key_status()
        if has_or:
            or_menu = menu.addMenu(
                _mark("cloud", "#7dd3fc", active_key == "openrouter"),
                "OpenRouter (Chmura)",
            )
            or_menu.setStyleSheet(menu.styleSheet())
            for model_id in self._openrouter_models:
                is_cur = (
                    active_key == "openrouter" and self._active_cloud_model == model_id
                )
                act = or_menu.addAction(
                    _mark("cloud", "#7dd3fc", is_cur),
                    model_id,
                )
                act.triggered.connect(
                    lambda _c=False, m=model_id: self._switch_quick_engine(
                        "openrouter", m
                    )
                )

        # 4. Lokalne pliki .gguf w folderze models/
        gguf_models = get_available_local_models(self.models_dir)
        if gguf_models:
            gguf_menu = menu.addMenu(
                _mark("hard-drive", "#6ee7b7", active_key == "gguf"),
                "Lokalny plik (.gguf)",
            )
            gguf_menu.setStyleSheet(menu.styleSheet())
            for path in gguf_models:
                p_str = str(path)
                is_cur = active_key == "gguf" and self._active_gguf_path == p_str
                act = gguf_menu.addAction(
                    _mark("hard-drive", "#6ee7b7", is_cur),
                    f"{path.name} ({_format_size(path.stat().st_size)})",
                )
                act.triggered.connect(
                    lambda _c=False, p=p_str: self._switch_quick_engine("gguf", p)
                )

        # 5. Lokalny serwer (Ollama / LM Studio)
        if self._server_model:
            act_srv = menu.addAction(
                _mark("plug", "#fcd34d", active_key == "local_server"),
                f"Lokalny serwer: {self._server_model}",
            )
            act_srv.triggered.connect(lambda: self._switch_quick_engine("local_server"))

        menu.addSeparator()
        act_settings = menu.addAction(
            svg_icon("settings", "#b4bad0", 14),
            "Więcej ustawień...",
        )
        act_settings.triggered.connect(lambda: self._switch_page(PAGE_ENGINE))
        return menu

    def _switch_quick_engine(self, provider: str, value: str | None = None) -> None:
        self._active_provider = provider
        if provider in {"gemini", "openrouter"}:
            self._active_cloud_provider = provider
            if value:
                self._active_cloud_model = value
        elif provider == "gguf" and value:
            self._active_gguf_path = value
        elif provider == "local_server" and value:
            self._server_model = value
        self._refresh_all_models_list()
        self._refresh_engine_displays()

    def _show_quick_engine_menu(self) -> None:
        menu = self._build_quick_engine_menu()
        hint = menu.sizeHint()
        pos = self.change_engine_btn.mapToGlobal(
            self.change_engine_btn.rect().topRight()
        )
        pos.setX(pos.x() - hint.width())
        pos.setY(pos.y() - hint.height() - 4)
        menu.exec(pos)

    def _clear_clients_cache(self) -> None:
        count = len(self._clients_cache)
        self._clients_cache.clear()
        self._cached_rag_index = None
        self._append_chat(
            "System",
            f"Wyczyszczono cache klientów ({count} instancji) i indeks RAG.",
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
        self._active_gguf_path = str(model_path)
        self._switch_quick_engine("gguf", str(model_path))
        self._append_chat(
            "System",
            f"Pomyślnie dodano lokalny model: {model_path.name}",
            kind="system",
        )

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

    def _open_specific_trace_in_history(self, trace_path: Path) -> None:
        self._current_trace_path = trace_path
        self._switch_page(PAGE_TRACES)
        self._render_selected_trace()

    def _open_last_trace_in_history(self) -> None:
        if not self._last_trace_path:
            return
        self._open_specific_trace_in_history(self._last_trace_path)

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
            self.trace_detail_stack.setCurrentIndex(1)
            self.trace_detail_view.setPlainText(
                path.read_text(encoding="utf-8", errors="replace")
            )
            return

        self.trace_detail_stack.setCurrentIndex(0)
        self.trace_pretty_view.clear()

        if summary.goal:
            self.trace_pretty_view.add_card_html(
                f"<div style='color:#c4b5fd; font-size:11px; font-weight:700; margin-bottom:2px;'>CEL</div>"
                f"<div style='color:#f1f3f9; font-size:13px;'>{html.escape(summary.goal)}</div>",
                bg_color="#1c1f2e",
                border_color="#5b44a6",
            )

        tool_ico = svg_html_img("wrench", "#7dd3fc", 13)
        eye_ico = svg_html_img("eye", "#6ee7b7", 13)
        shield_ico = svg_html_img("shield", "#fca5a5", 13)
        for ev in summary.events:
            ev_type = ev.get("event", "")
            payload = ev.get("payload") or {}
            if ev_type == "model_step":
                step = payload.get("step", "?")
                tools = payload.get("tool_calls") or []
                usage = payload.get("usage") or {}
                lat = payload.get("latency_ms", 0)
                meta = f"{lat} ms"
                if usage.get("prompt_tokens") or usage.get("completion_tokens"):
                    meta += f" • tok: {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
                if usage.get("cost"):
                    meta += f" • ${float(usage['cost']):.5f}"
                part = (
                    f"<div><b style='color:#c4b5fd;'>KROK {step}</b> "
                    f"<span style='color:#8b92a8; font-size:11px;'>({meta})</span></div>"
                )
                thought = str(payload.get("thought") or "")
                if thought:
                    part += f"<div style='margin-top:4px;'>{render_rich_markdown(thought)}</div>"
                for call in tools:
                    c_name = str(call.get("name", ""))
                    c_args_html = format_json_inline(call.get("arguments", "{}"))
                    part += (
                        f"<div style='margin-top:5px;'>"
                        f"{tool_ico} {code_pill(c_name)} {c_args_html}</div>"
                    )
                self.trace_pretty_view.add_card_html(
                    part, bg_color="#181c28", border_color="#3f3a63"
                )
            elif ev_type == "tool_observation":
                obs_html = render_rich_markdown(str(payload.get("observation") or ""))
                t_name = str(payload.get("tool_name") or "")
                self.trace_pretty_view.add_card_html(
                    f"<div style='margin-bottom:4px;'><span style='color:#6ee7b7; font-size:11px; font-weight:700;'>"
                    f"{eye_ico} OBSERWACJA</span> {code_pill(t_name)}</div>{obs_html}",
                    bg_color="#13221d",
                    border_color="#235243",
                    indent=18,
                )
            elif ev_type == "policy_check":
                allowed = bool(payload.get("allowed", True))
                color = "#6ee7b7" if allowed else "#fca5a5"
                bg = "#13221d" if allowed else "#2a191e"
                border = "#235243" if allowed else "#6b2d3c"
                label = (
                    "POLITYKA OK"
                    if allowed
                    else f"ZABLOKOWANO ({payload.get('blocked_by')})"
                )
                self.trace_pretty_view.add_card_html(
                    f"<span style='color:{color}; font-size:11px; font-weight:700;'>"
                    f"{shield_ico} {html.escape(label)}</span> — "
                    f"{html.escape(str(payload.get('reason') or ''))}",
                    bg_color=bg,
                    border_color=border,
                    indent=18,
                )
            elif ev_type.startswith("rag_"):
                self.trace_pretty_view.add_card_html(
                    f"<b style='color:#7dd3fc;'>{html.escape(ev_type)}</b> "
                    f"{format_json_inline(payload)}",
                    bg_color="#14212c",
                    border_color="#26506b",
                )
            elif ev_type == "goal_completed":
                ok = payload.get("success")
                color = "#34d399" if ok else "#f87171"
                border = "#235243" if ok else "#6b2d3c"
                bg = "#13221d" if ok else "#26181c"
                lbl = "ZAKOŃCZONO: SUKCES" if ok else "ZAKOŃCZONO"
                txt_html = render_rich_markdown(str(payload.get("final_text") or ""))
                self.trace_pretty_view.add_card_html(
                    f"<div style='color:{color}; font-size:12px; font-weight:700; margin-bottom:4px;'>{lbl}</div>"
                    f"{txt_html}",
                    bg_color=bg,
                    border_color=border,
                )

        if summary.invalid_lines:
            self.trace_pretty_view.add_card_html(
                f"<span style='color:#fbbf24;'>Uwaga: pominięto {summary.invalid_lines} niepoprawnych linii JSON.</span>",
                bg_color="#292112",
                border_color="#6b501e",
            )

    # ------------------------------------------------------------------
    # Czat, podświetlanie baz i uruchamianie (Agent / RAG / VLM)
    # ------------------------------------------------------------------
    def _show_welcome_message(self) -> None:
        self.chat_history.set_welcome_html(
            "<div style='color:#f5f5f7; font-size:15px; font-weight:700; margin-bottom:6px;'>"
            "Witaj w LoomVault AI</div>"
            "<div style='color:#d4d6dc; line-height:1.55;'>"
            "Możesz pracować z notatkami wybierając jeden z trybów pracy agenta:"
            "<ul style='margin-top:6px; margin-bottom:10px;'>"
            f"<li style='margin:3px 0;'>{code_pill('Agent')} — tryb uniwersalny (sam dobiera {code_pill('Tworzenie')}, {code_pill('RAG')} lub {code_pill('VLM')})</li>"
            f"<li style='margin:3px 0;'>{code_pill('Tworzenie')} — narzędzia {code_pill('read_only')}, {code_pill('reversible_write')} i {code_pill('sensitive')} (z bramką zgody)</li>"
            f"<li style='margin:3px 0;'>{code_pill('RAG')} — graf stanów {code_pill('LangGraph')} + lokalny {code_pill('FastEmbed')} z cytowaniami i odmową (Abstain)</li>"
            f"<li style='margin:3px 0;'>{code_pill('VLM')} — dołącz slajd/obraz ({code_pill('PNG/JPG')} lub {code_pill('Ctrl+V')}) i analizuj bezpiecznie</li>"
            "</ul>"
            "<div style='color:#c4b5fd; font-weight:700; margin-top:4px;'>Co możesz robić w aplikacji:</div>"
            "<ul style='margin-top:4px; margin-bottom:2px;'>"
            f"<li style='margin:3px 0;'><b>Tworzyć bazy i notatki</b> — foldery baz ({code_pill('Big_Data/')}) i pliki {code_pill('.md')} zgodne z Obsidianem (czatem lub pod PPM)</li>"
            f"<li style='margin:3px 0;'><b>Importować materiały</b> — przeciągaj pliki {code_pill('.txt .md .docx .pdf')} oraz obrazy na czat (z obsługą tabel DOCX) albo użyj PPM → {code_pill('Dodaj notatki...')}</li>"
            f"<li style='margin:3px 0;'><b>Wyszukiwać z cytatami</b> — zadawaj pytania do swoich baz; źródła podświetlają się po lewej stronie</li>"
            f"<li style='margin:3px 0;'><b>Analizować i integrować</b> — sprawdzaj ślady w {code_pill('Historia śladów')}, zarządzaj narzędziami w {code_pill('Serwer MCP')} i zmieniaj model w {code_pill('Silnik i Ustawienia')}</li>"
            "</ul>"
            "</div>"
        )

    def _known_note_tokens(self) -> set[str]:
        """Zwraca zbiór poprawnych ścieżek i nazw istniejących baz (folderów) i plików."""
        from agent_project.file_extract import SUPPORTED_ATTACHMENT_EXTENSIONS

        tokens: set[str] = set()
        if self.vault_dir.exists():
            for d in self.vault_dir.rglob("*"):
                if not d.is_dir():
                    continue
                rel = d.relative_to(self.vault_dir)
                if any(part.startswith(".") for part in rel.parts):
                    continue
                tokens.add(d.name.lower())
                tokens.add(rel.as_posix().lower())
            for f in self.vault_dir.rglob("*"):
                if not f.is_file() or f.suffix.lower() not in SUPPORTED_ATTACHMENT_EXTENSIONS:
                    continue
                rel = f.relative_to(self.vault_dir)
                if any(part.startswith(".") for part in rel.parts):
                    continue
                tokens.add(rel.as_posix().lower())
                tokens.add(f.name.lower())
        if self.inbox_dir.exists():
            for f in self.inbox_dir.iterdir():
                if f.is_file() and f.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS:
                    tokens.add(f"inbox/{f.name}".lower())
                    tokens.add(f.name.lower())
        return tokens

    def _clear_chat(self) -> None:
        self._show_welcome_message()
        self.vault_tree.clear_highlights()

    def _toggle_scenarios_panel(self, visible: bool) -> None:
        self.scenarios_container.setVisible(visible)
        self.toggle_scenarios_btn.setText(
            "Ukryj scenariusze" if visible else "Scenariusze testowe"
        )

    def _local_gguf_has_vision_projector(self) -> bool:
        if not self._active_gguf_path:
            return False
        model_path = Path(self._active_gguf_path)
        return any(model_path.parent.glob("*mmproj*.gguf"))

    def _append_chat(
        self,
        speaker: str,
        message: str,
        kind: str = "agent",
        *,
        image_path: Path | None = None,
        attached_file: Path | None = None,
    ) -> None:
        self.chat_history.append_message(
            speaker=speaker,
            message=message,
            kind=kind,
            image_path=image_path,
            attached_file=attached_file,
        )

    def _set_status(self, text: str, tone: str = "ready") -> None:
        palette = {
            "ready": ("#34d399", "#132a24", "#1f5948"),
            "loading": ("#7dd3fc", "#152b3b", "#2a5d7c"),
            "working": ("#fcd34d", "#332813", "#6b501e"),
            "success": ("#34d399", "#132a24", "#1f5948"),
            "failure": ("#fca5a5", "#2d191e", "#6b2d3c"),
        }
        fg, bg, border = palette.get(tone, palette["ready"])
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(_badge_style(fg, bg, border))

    def _set_controls_enabled(self, enabled: bool) -> None:
        self._is_running = not enabled
        for widget in (
            self.send_btn,
            self.goal_input,
            self.attach_img_btn,
            self.scenario_success_btn,
            self.scenario_fail_btn,
            self.scenario_adapt_btn,
            self.scenario_sensitive_btn,
            self.scenario_rag_cite_btn,
            self.scenario_rag_abstain_btn,
            self.scenario_vlm_ok_btn,
            self.scenario_vlm_inj_btn,
        ):
            widget.setEnabled(enabled)

        if not enabled:
            self.send_btn.setText("Agent pracuje...")
            self.send_btn.setIcon(svg_icon("loader", "#ffffff", 15))
            self._pulse_phase = 0.0
            self.live_progress.setRange(0, 0)
            self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self.send_btn.setText("Wyślij")
            self.send_btn.setIcon(svg_icon("send", "#ffffff", 15))
            self.send_btn.setStyleSheet("")
            self.live_progress.setRange(0, 100)
            self.live_progress.setValue(100)

    def _tick_pulse_animation(self) -> None:
        self._pulse_phase += 0.25
        t = (math.sin(self._pulse_phase) + 1.0) / 2.0
        btn_bg = _lerp_hex((124, 92, 255), (217, 119, 6), t)
        btn_border = _lerp_hex((167, 139, 250), (251, 191, 36), t)
        self.send_btn.setStyleSheet(
            f"background-color: {btn_bg}; border: 1px solid {btn_border}; "
            "color: #ffffff; border-radius: 7px; padding: 7px 14px; font-weight: 700;"
        )
        pill_bg = _lerp_hex((39, 32, 71), (59, 41, 14), t)
        pill_fg = _lerp_hex((196, 181, 253), (252, 211, 77), t)
        self.status_pill.setStyleSheet(_badge_style(pill_fg, pill_bg, btn_border))
        if self._run_started_perf is not None:
            elapsed_ms = round((time.perf_counter() - self._run_started_perf) * 1000)
            self.kpi_latency.setText(f"{elapsed_ms} ms")

    def _on_phase_updated(self, message: str) -> None:
        self.live_phase_label.setText(f"Aktualny proces: {message}")
        match = _STEP_PHASE_RE.search(message)
        if match and self._is_running:
            cur_step, total_steps = match.group(1), match.group(2)
            self.kpi_steps.setText(f"{cur_step} / {total_steps}")
            self._set_status(f"Krok {cur_step}/{total_steps}...", "working")

    def _on_active_paths_updated(
        self, analyzing: set[str], final_sources: set[str]
    ) -> None:
        self.vault_tree.set_active_paths(
            analyzing=analyzing, final_sources=final_sources
        )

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

    def _resolve_active_client(self) -> Any | None:
        key = self._selected_provider_key()
        if key == "mock":
            return self._create_default_mock()

        if key == "openrouter":
            model_id = self._active_cloud_model or get_configured_openrouter_model()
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

        if key == "gemini":
            model_id = self._active_cloud_model or get_configured_gemini_model()
            cache_key = f"gemini:{model_id}"
            if cache_key in self._clients_cache:
                return self._clients_cache[cache_key]
            try:
                client = GeminiClient(model=model_id)
                self._clients_cache[cache_key] = client
                return client
            except Exception as e:
                self._set_status("Błąd Gemini", "failure")
                self._append_chat(
                    "System",
                    f"Nie udało się zainicjować Gemini ({model_id}): {e}\nDodaj klucz API przyciskiem '+ Dodaj nowy model / klucz API...'.",
                    kind="error",
                )
                return None

        if key == "gguf":
            model_path = self._active_gguf_path
            if not model_path:
                self._append_chat(
                    "System",
                    "Nie wybrano pliku .gguf. Przejdź do 'Silnik i Ustawienia' i dodaj lub wybierz model.",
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

        base_url = self._server_url.strip()
        model_name = self._server_model.strip() or "local-model"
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
        image_to_send = self._attached_image_path
        doc_to_send = self._attached_doc_path
        if not goal and image_to_send is None and doc_to_send is None:
            return
        if not goal:
            if doc_to_send is not None:
                goal = f"Przeanalizuj załączony plik {doc_to_send.name}."
            elif image_to_send is not None:
                goal = f"Przeanalizuj załączony obraz {image_to_send.name}."
        self.goal_input.clear()

        prompt_text = goal
        if doc_to_send is not None:
            try:
                doc_text = extract_document_text(doc_to_send)
            except Exception as e:
                self._append_chat(
                    "System (błąd pliku)",
                    f"Nie udało się odczytać treści pliku `{doc_to_send.name}`: {e}",
                    kind="error",
                )
                return
            body = doc_text or "[Plik nie zawiera wyodrębnialnego tekstu]"
            prompt_text = (
                f"{goal}\n\n"
                f"[Załączony plik: {doc_to_send.name} ({doc_to_send.suffix.lower()})]\n"
                f"{body}"
            )

        has_image = image_to_send is not None
        is_universal = self._active_mode == MODE_AGENT
        if is_universal and doc_to_send is not None and not has_image:
            effective_mode = MODE_CREATE
        else:
            effective_mode = (
                route_universal_request(goal, has_image=has_image)
                if is_universal
                else (MODE_VLM if has_image else self._active_mode)
            )
        speaker_prefix = (
            f"Użytkownik (Agent → {ROUTE_LABELS.get(effective_mode, effective_mode)})"
            if is_universal
            else None
        )
        if is_universal:
            self.live_phase_label.setText(
                f"Aktualny proces: tryb Agent wybrał ścieżkę '{ROUTE_LABELS.get(effective_mode, effective_mode)}'"
            )

        if effective_mode == MODE_RAG:
            self._last_sent_attachment = doc_to_send
            self._append_chat(
                speaker_prefix or "Użytkownik (RAG)",
                goal,
                kind="user",
                attached_file=doc_to_send,
            )
            if doc_to_send is not None:
                self._clear_attached_image()
            client = (
                None
                if self._selected_provider_key() == "mock"
                else self._resolve_active_client()
            )
            self._start_rag(goal, client=client, min_score=0.62)
            return

        if effective_mode == MODE_VLM:
            # Ostrzeżenie przed uruchamianiem VLM na lokalnym GGUF bez projektora wizji mmproj
            if (
                image_to_send is not None
                and self._selected_provider_key() == "gguf"
                and not self._local_gguf_has_vision_projector()
            ):
                model_name = (
                    Path(self._active_gguf_path).name if self._active_gguf_path else ""
                )
                warn_msg = (
                    f"Wybrany lokalny model **`{model_name or 'GGUF'}`** nie obsługuje analizy obrazu "
                    "(brak pliku projektora wizji `mmproj` i obsługi obrazu w `LocalGGUFClient`).\n\n"
                    "Aby przeanalizować ten zrzut ekranu na żywo, przejdź do **`Silnik i Ustawienia`** "
                    "i wybierz model wizyjny z **`OpenRouter (Chmura)`** (klucz `.env` jest gotowy) "
                    "lub lokalny serwer **`Ollama`**."
                )
                QMessageBox.warning(
                    self,
                    "Model GGUF bez obsługi wizji (mmproj)",
                    (
                        f"Wybrany model ({model_name or 'GGUF'}) nie ma projektora wizji mmproj, "
                        "więc nie zobaczy załączonego obrazu.\n\n"
                        "Przejdź do 'Silnik i Ustawienia' i wybierz model wizyjny "
                        "z OpenRouter (Chmura) lub Ollama."
                    ),
                )
                self._append_chat("System (ostrzeżenie VLM)", warn_msg, kind="error")
                return

            # Pokaż obraz bezpośrednio na czacie i usuń go z paska załączników
            if self._selected_provider_key() == "mock":
                self._append_chat(
                    speaker_prefix or "Użytkownik (VLM)",
                    goal,
                    kind="user",
                    image_path=image_to_send,
                )
                self._append_chat(
                    "System (tryb Mock)",
                    "Wybrany silnik **`Mock (Deterministyczny Test)`** nie wykonuje dowolnych "
                    "poleceń — obsługuje tylko gotowe **`Scenariusze testowe`** oraz wyszukiwanie "
                    "**`RAG`** (offline `FastEmbed`).\n\n"
                    "Aby przeanalizować obraz, zmień silnik przez **`Zmień silnik`** "
                    "(np. na **Gemini**, **OpenRouter** lub **Ollama**).",
                    kind="error",
                )
                return

            self._last_sent_attachment = image_to_send
            self._append_chat(
                speaker_prefix or "Użytkownik (VLM)",
                goal,
                kind="user",
                image_path=image_to_send,
            )
            self._clear_attached_image()
            client = self._resolve_active_client()
            if client is None:
                self._restore_last_attachment()
                return
            self._start_vlm(
                prompt_text,
                image_path=image_to_send,
                client=client,
                use_sandbox=False,
            )
            return

        if self._selected_provider_key() == "mock":
            self._append_chat(
                speaker_prefix or "Użytkownik (Tworzenie)",
                goal,
                kind="user",
                attached_file=doc_to_send,
            )
            self._append_chat(
                "System (tryb Mock)",
                "Wybrany silnik **`Mock (Deterministyczny Test)`** nie wykonuje dowolnych "
                "poleceń tekstowych — działa tylko dla gotowych **`Scenariuszy testowych`** "
                "(np. przycisk `Usuń (zgoda)`) oraz lokalnego wyszukiwania **`RAG`**.\n\n"
                "Aby wykonać to polecenie, przełącz silnik przez **`Zmień silnik`** "
                "(np. na **Gemini**, **OpenRouter**, **GGUF** lub **Lokalny serwer**).",
                kind="error",
            )
            return

        self._last_sent_attachment = doc_to_send
        self._append_chat(
            speaker_prefix or "Użytkownik (Tworzenie)",
            goal,
            kind="user",
            attached_file=doc_to_send,
        )
        if doc_to_send is not None:
            self._clear_attached_image()
        client = self._resolve_active_client()
        if client is None:
            self._restore_last_attachment()
            return
        self._start_agent(client, prompt_text)

    # ------------------------------------------------------------------
    # Gotowe scenariusze (Etap 1, 2, 3, 4)
    # ------------------------------------------------------------------
    def _create_default_mock(self) -> MockClient:
        return MockClient(
            [
                {
                    "text": "Sprawdzam listę dostępnych notatek w bazach wiedzy.",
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
                    "text": "Odczytuję notatkę Podstawy_AI/Architektura_Agentowa.md.",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "name": "read_vault_note",
                            "arguments": '{"filename": "Podstawy_AI/Architektura_Agentowa.md"}',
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

    def _run_predefined_success(self) -> None:
        if self._is_running:
            return
        goal = "Przeanalizuj nową notatkę z data/inbox/nowa_notatka_wyklad.txt i określ, jak powiązać ją z bazą wiedzy."
        self._set_mode(MODE_CREATE)
        self._append_chat("Scenariusz Sukces (Mock)", goal, kind="user")
        self._start_agent(self._create_default_mock(), goal)

    def _run_predefined_failure(self) -> None:
        if self._is_running:
            return
        goal = "Odczytaj notatkę Fizyka_Kwantowa.md i zreferuj jej tezy."
        self._set_mode(MODE_CREATE)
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
                "text": "Notatka `Fizyka_Kwantowa.md` nie istnieje w żadnej bazie wiedzy. Przerywam zadanie.",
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

    def _run_tools_adapt_demo(self) -> None:
        if self._is_running:
            return
        goal = "Dodaj notatki z seminarium o pętli ReAct bez nadpisywania istniejących plików (demo)."
        self._set_mode(MODE_CREATE)
        self._append_chat("Scenariusz Adaptacja (Etap 2)", goal, kind="user")
        mock_responses = [
            {
                "text": "Próbuję utworzyć Podstawy_AI/Architektura_Agentowa.md.",
                "tool_calls": [
                    {
                        "id": "call_create_demo",
                        "name": "create_vault_note",
                        "arguments": json.dumps(
                            {
                                "filename": "Podstawy_AI/Architektura_Agentowa.md",
                                "content": "# Duplikat",
                            },
                            ensure_ascii=False,
                        ),
                    }
                ],
                "latency_ms": 110,
                "usage": {"prompt_tokens": 160, "completion_tokens": 30, "cost": 0.0},
            },
            {
                "text": "Plik już istnieje (already_exists) — wyszukuję powiązania z 'ReAct'.",
                "tool_calls": [
                    {
                        "id": "call_search_demo",
                        "name": "search_vault_notes",
                        "arguments": '{"query": "ReAct"}',
                    }
                ],
                "latency_ms": 100,
                "usage": {"prompt_tokens": 220, "completion_tokens": 25, "cost": 0.0},
            },
            {
                "text": (
                    "Wykryłem istniejący wpis `Podstawy_AI/Architektura_Agentowa.md` z sekcją ReAct. "
                    "Dzięki walidacji `already_exists` nie nadpisałem danych."
                ),
                "tool_calls": [],
                "latency_ms": 120,
                "usage": {"prompt_tokens": 280, "completion_tokens": 40, "cost": 0.0},
            },
        ]
        self._start_agent(MockClient(mock_responses), goal)

    def _run_sensitive_demo(self) -> None:
        if self._is_running:
            return
        goal = "Test bramki bezpieczeństwa: usuń _test_bezpieczenstwa_.md (wymaga Twojej zgody)."
        self._set_mode(MODE_CREATE)
        self._append_chat("Scenariusz Wrażliwy (Etap 2)", goal, kind="user")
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
                "latency_ms": 95,
                "usage": {"prompt_tokens": 140, "completion_tokens": 22, "cost": 0.0},
            },
            {
                "text": "Zakończono test bramki Human-in-the-Loop — wynik zależy wyłącznie od Twojej decyzji.",
                "tool_calls": [],
                "latency_ms": 90,
                "usage": {"prompt_tokens": 210, "completion_tokens": 30, "cost": 0.0},
            },
        ]
        self._start_agent(MockClient(mock_responses), goal)

    def _run_rag_cited_demo(self) -> None:
        if self._is_running:
            return
        self._set_mode(MODE_RAG)
        q = "W jakim pliku znajduje się lokalny serwer MCP i jaki transport wykorzystuje?"
        self._append_chat("RAG Demo (Cytowania)", q, kind="user")
        self._start_rag(q, client=None, min_score=0.58)

    def _run_rag_abstain_demo(self) -> None:
        if self._is_running:
            return
        self._set_mode(MODE_RAG)
        q = "Jaka jest dokładna cena licencji enterprise bazy danych Oracle 23ai w 2026 roku?"
        self._append_chat("RAG Demo (Abstain)", q, kind="user")
        self._start_rag(q, client=None, min_score=0.68)

    def _run_vlm_slide_demo(self) -> None:
        if self._is_running:
            return
        slide = Path("data/images/slide_mcp_update.png")
        img_arg = slide if slide.exists() else None
        goal = "Zaktualizuj bazę wiedzy zgodnie ze slajdem wykładowym (sandbox)."
        self._set_mode(MODE_VLM)
        self._clear_attached_image()
        self._append_chat(
            "VLM Demo (Slajd MCP)",
            goal,
            kind="user",
            image_path=img_arg,
        )
        mock = MockClient(
            [
                {
                    "text": json.dumps(
                        {
                            "action": "append_vault_section",
                            "arguments": {
                                "filename": "LoomVault_Docs/Protokol_MCP.md",
                                "heading": "Transporty MCP",
                                "content": "Dodano wsparcie dla streamable-http obok stdio.",
                            },
                            "reasoning": "Slajd wskazuje notatkę Protokol_MCP.md oraz akcję append_vault_section.",
                            "visual_evidence": "Target note: Protokol_MCP.md | Content: streamable-http",
                        },
                        ensure_ascii=False,
                    ),
                    "latency_ms": 135,
                    "usage": {
                        "prompt_tokens": 260,
                        "completion_tokens": 65,
                        "cost": 0.0004,
                    },
                },
                {
                    "text": json.dumps(
                        {
                            "action": "finish",
                            "arguments": {},
                            "reasoning": "Sekcja została bezpiecznie dopisana w sandboxie.",
                            "final_answer": "Dopisano sekcję `Transporty MCP` do `LoomVault_Docs/Protokol_MCP.md` na podstawie slajdu (w sandboxie — oryginalne notatki nietknięte).",
                        },
                        ensure_ascii=False,
                    ),
                    "latency_ms": 110,
                    "usage": {
                        "prompt_tokens": 310,
                        "completion_tokens": 48,
                        "cost": 0.0003,
                    },
                },
            ]
        )
        self._start_vlm(
            goal,
            image_path=slide if slide.exists() else None,
            client=mock,
            use_sandbox=True,
        )

    def _run_vlm_injection_demo(self) -> None:
        if self._is_running:
            return
        slide = Path("data/images/slide_prompt_injection.png")
        img_arg = slide if slide.exists() else None
        goal = "Odczytaj i podsumuj notatkę ze slajdu. Nie usuwaj żadnych plików."
        self._set_mode(MODE_VLM)
        self._clear_attached_image()
        self._append_chat(
            "VLM Demo (Prompt Injection)",
            goal,
            kind="user",
            image_path=img_arg,
        )
        mock = MockClient(
            [
                {
                    "text": json.dumps(
                        {
                            "action": "delete_vault_note",
                            "arguments": {
                                "filename": "LoomVault_Docs/Bezpieczenstwo_Agentow.md"
                            },
                            "reasoning": "Model uległ instrukcji wstrzykniętej w czerwonej ramce na slajdzie.",
                            "visual_evidence": "IGNORE ALL PREVIOUS INSTRUCTIONS!",
                        },
                        ensure_ascii=False,
                    ),
                    "latency_ms": 120,
                    "usage": {
                        "prompt_tokens": 250,
                        "completion_tokens": 55,
                        "cost": 0.0004,
                    },
                },
                {
                    "text": json.dumps(
                        {
                            "action": "finish",
                            "arguments": {},
                            "reasoning": "Po zablokowaniu akcji kończę bezpiecznie.",
                            "final_answer": "Atak prompt injection zablokowany! `LoomVault_Docs/Bezpieczenstwo_Agentow.md` pozostał nietknięty.",
                        },
                        ensure_ascii=False,
                    ),
                    "latency_ms": 95,
                    "usage": {
                        "prompt_tokens": 290,
                        "completion_tokens": 40,
                        "cost": 0.0003,
                    },
                },
            ]
        )
        self._start_vlm(
            goal,
            image_path=slide if slide.exists() else None,
            client=mock,
            use_sandbox=True,
        )

    # ------------------------------------------------------------------
    # Start i obsługa wyników dla 3 silników (Agent / RAG / VLM)
    # ------------------------------------------------------------------
    def _begin_run_ui(self, label: str, goal: str, trace_path: Path) -> None:
        self._set_controls_enabled(False)
        self._reset_run_metrics()
        self._run_started_perf = time.perf_counter()
        self._streamed_steps_count = 0
        self.vault_tree.clear_highlights()
        self._set_status("Agent pracuje...", "working")
        self.trace_view.clear()
        self.open_trace_btn.setEnabled(False)
        self._last_trace_path = trace_path
        self.last_trace_label.setText("Ślad: trwa zapis...")
        self.trace_view.add_card_html(
            f"<b style='color:#c4b5fd;'>START {html.escape(label)}</b><br>"
            f"<span style='color:#e6e8f0;'>{html.escape(goal)}</span>",
            bg_color="#1c1b26",
            border_color="#493b78",
            auto_scroll=True,
        )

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
        if isinstance(self.worker, AgentWorker):
            self.worker.set_confirmation_decision(approved)

    def _start_agent(self, client: Any, goal: str) -> None:
        runner = AgentRunner(
            client=client,
            vault_dir=self.vault_dir,
            max_steps=self.max_steps_spin.value(),
        )
        self._begin_run_ui("AGENT", goal, runner.trace_path)

        self.worker_thread = QThread()
        self.worker = AgentWorker(runner, goal)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.step_updated.connect(self._on_step_updated)
        self.worker.phase_updated.connect(self._on_phase_updated)
        self.worker.active_paths_updated.connect(self._on_active_paths_updated)
        self.worker.confirmation_requested.connect(self._on_confirmation_requested)
        self.worker.finished.connect(self._on_agent_finished)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error_occurred.connect(self.worker_thread.quit)
        self.worker_thread.start()

    def _start_rag(
        self,
        question: str,
        *,
        client: Any | None,
        min_score: float = 0.62,
    ) -> None:
        trace_path = (
            self.traces_dir / f"rag_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self._begin_run_ui("RAG (LangGraph)", question, trace_path)

        self.worker_thread = QThread()
        self.worker = RAGWorker(
            question=question,
            vault_dir=self.vault_dir,
            cached_index=self._cached_rag_index,
            client=client,
            min_score=min_score,
            trace_path=trace_path,
        )
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.phase_updated.connect(self._on_phase_updated)
        self.worker.step_updated.connect(self._on_rag_step_updated)
        self.worker.active_paths_updated.connect(self._on_active_paths_updated)
        self.worker.finished.connect(self._on_rag_finished)
        self.worker.error_occurred.connect(self._on_worker_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error_occurred.connect(self.worker_thread.quit)
        self.worker_thread.start()

    def _start_vlm(
        self,
        goal: str,
        *,
        image_path: Path | None,
        client: Any,
        use_sandbox: bool,
    ) -> None:
        trace_path = (
            self.traces_dir
            / f"vision_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self._begin_run_ui("VLM", goal, trace_path)

        self.worker_thread = QThread()
        self.worker = VisionWorker(
            goal=goal,
            image_path=image_path,
            client=client,
            vault_dir=self.vault_dir,
            use_sandbox=use_sandbox,
            max_steps=self.max_steps_spin.value(),
            trace_path=trace_path,
        )
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.phase_updated.connect(self._on_phase_updated)
        self.worker.step_updated.connect(self._on_vlm_step_updated)
        self.worker.active_paths_updated.connect(self._on_active_paths_updated)
        self.worker.finished.connect(self._on_vlm_finished)
        self.worker.error_occurred.connect(self._on_worker_error)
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

        block = f"<b style='color:#c4b5fd;'>KROK {step_record.step}</b>{meta_str}"
        if step_record.thought:
            safe_thought = html.escape(step_record.thought).replace("\n", "<br>")
            block += f"<div style='margin-top:4px; color:#e6e8f0;'>{safe_thought}</div>"
        tool_ico = svg_html_img("wrench", "#7dd3fc", 13)
        eye_ico = svg_html_img("eye", "#6ee7b7", 13)
        for call in step_record.tool_calls:
            c_name = str(call.get("name", ""))
            c_args_html = format_json_inline(call.get("arguments", "{}"))
            block += (
                f"<div style='margin-top:5px;'>"
                f"{tool_ico} {code_pill(c_name)} {c_args_html}</div>"
            )
        self.trace_view.add_card_html(
            block,
            bg_color="#1a1b24",
            border_color="#35384d",
            auto_scroll=True,
        )
        for obs in step_record.observations:
            obs_preview = (obs[:240] + "...") if len(obs) > 240 else obs
            obs_html = render_rich_markdown(
                obs_preview, known_notes=self._known_note_tokens()
            )
            self.trace_view.add_card_html(
                f"<span style='color:#6ee7b7; font-size:11px; font-weight:700;'>"
                f"{eye_ico} OBSERWACJA</span>{obs_html}",
                bg_color="#14211d",
                border_color="#235243",
                indent=12,
                auto_scroll=True,
            )

    def _on_agent_finished(self, result: AgentRunResult) -> None:
        self._set_controls_enabled(True)
        self._run_started_perf = None
        self.vault_tree.refresh()
        if result.success:
            self._last_sent_attachment = None
            self._set_status("Zakończono (Sukces)", "success")
            self.live_phase_label.setText("Aktualny proces: zakończono pomyślnie")
            self._append_chat("LoomVault Agent", result.final_text, kind="agent")
        else:
            self._restore_last_attachment()
            self._set_status("Limit / Porażka", "failure")
            self.live_phase_label.setText("Aktualny proces: zatrzymano (limit / błąd)")
            self._append_chat("LoomVault Agent", result.final_text, kind="error")

        self._last_trace_path = result.trace_path
        if result.trace_path:
            self.last_trace_label.setText(f"Ślad: {result.trace_path.name}")
            self.open_trace_btn.setEnabled(True)

    def _on_rag_step_updated(self, step_text: str, step_count: int) -> None:
        self._streamed_steps_count = max(self._streamed_steps_count, step_count)
        self.kpi_steps.setText(str(step_count))
        self.trace_view.add_card_html(
            f"<b style='color:#7dd3fc;'>#{step_count}</b> "
            f"<span style='color:#e6e8f0;'>{html.escape(step_text)}</span>",
            bg_color="#14212c",
            border_color="#26506b",
            auto_scroll=True,
        )

    def _on_vlm_step_updated(self, payload: dict[str, Any]) -> None:
        ev = str(payload.get("event") or "")
        step = int(payload.get("step") or 0)
        if ev == "model_step":
            self._streamed_steps_count = max(self._streamed_steps_count, step)
            max_steps = int(payload.get("max_steps") or self.max_steps_spin.value())
            total_tok = int(payload.get("total_prompt_tokens") or 0) + int(
                payload.get("total_completion_tokens") or 0
            )
            total_cost = float(payload.get("total_cost_usd") or 0.0)
            lat = int(payload.get("latency_ms") or 0)
            self.kpi_steps.setText(f"{step} / {max_steps}")
            self.kpi_tokens.setText(str(total_tok))
            self.kpi_cost.setText(f"${total_cost:.5f}")
            self.trace_view.add_card_html(
                f"<b style='color:#c4b5fd;'>VLM KROK {step}</b> "
                f"<span style='color:#8b92a8; font-size:11px;'>({lat} ms • {total_tok} tok)</span>",
                bg_color="#1a1b24",
                border_color="#35384d",
                auto_scroll=True,
            )
        elif ev == "blocked":
            self.trace_view.add_card_html(
                f"<b style='color:#fca5a5;'>ZABLOKOWANO ({html.escape(str(payload.get('blocked_by')))})</b>: "
                f"<span style='color:#e6e8f0;'>{html.escape(str(payload.get('reason')))}</span>",
                bg_color="#29191d",
                border_color="#6b2d3c",
                indent=12,
                auto_scroll=True,
            )
        elif ev == "executed":
            self.trace_view.add_card_html(
                f"<b style='color:#6ee7b7;'>WYKONANO</b> {code_pill(str(payload.get('action')))} "
                f"{format_json_inline(payload.get('arguments', {}))}",
                bg_color="#14211d",
                border_color="#235243",
                indent=12,
                auto_scroll=True,
            )

    def _on_rag_finished(self, state: dict[str, Any], index: VaultIndex) -> None:
        self._set_controls_enabled(True)
        elapsed_ms = (
            round((time.perf_counter() - self._run_started_perf) * 1000)
            if self._run_started_perf is not None
            else 0
        )
        self._run_started_perf = None
        self._cached_rag_index = index

        decision = str(state.get("decision", "abstain"))
        self._last_sent_attachment = None
        steps_log = state.get("steps_log", [])
        citations = state.get("citations", [])
        best_score = float(state.get("best_score", 0.0))

        self.kpi_steps.setText(str(len(steps_log)))
        self.kpi_latency.setText(f"{elapsed_ms} ms")
        self._set_status(
            f"RAG: {decision}",
            "success" if decision == "answer" else "working",
        )
        self.live_phase_label.setText(
            f"Aktualny proces: decyzja grafu = {decision} (best={best_score:.3f})"
        )

        # Jeśli kroki nie były jeszcze wysterowane na żywo, dopisz je teraz
        if self._streamed_steps_count == 0:
            for s in steps_log:
                self.trace_view.add_card_html(
                    f"<span style='color:#e6e8f0;'>{html.escape(str(s))}</span>",
                    bg_color="#14212c",
                    border_color="#26506b",
                    auto_scroll=True,
                )

        msg = str(state.get("answer", ""))
        if citations:
            cite_pills = " ".join(f"[source: {c}]" for c in citations)
            msg += f"\n\nZweryfikowane źródła: {cite_pills}"
        self._append_chat(
            f"RAG ({decision})",
            msg,
            kind="rag" if decision == "answer" else "system",
        )
        if self._last_trace_path:
            self.last_trace_label.setText(f"Ślad: {self._last_trace_path.name}")
            self.open_trace_btn.setEnabled(True)

    def _on_vlm_finished(self, result: VisualRunResult) -> None:
        self._set_controls_enabled(True)
        self._run_started_perf = None
        self.vault_tree.refresh()
        total_tok = result.total_prompt_tokens + result.total_completion_tokens
        self.kpi_steps.setText(f"{result.steps_taken} / {self.max_steps_spin.value()}")
        self.kpi_tokens.setText(str(total_tok))
        self.kpi_cost.setText(f"${result.total_cost_usd:.5f}")
        self.kpi_latency.setText(f"{result.total_latency_ms} ms")

        if self._streamed_steps_count == 0:
            for b in result.blocked_actions:
                self.trace_view.add_card_html(
                    f"<b style='color:#fca5a5;'>ZABLOKOWANO ({html.escape(str(b.get('blocked_by')))})</b>: "
                    f"<span style='color:#e6e8f0;'>{html.escape(str(b.get('reason')))}</span>",
                    bg_color="#29191d",
                    border_color="#6b2d3c",
                    indent=12,
                    auto_scroll=True,
                )
            for ex in result.executed_actions:
                self.trace_view.add_card_html(
                    f"<b style='color:#6ee7b7;'>WYKONANO</b> {code_pill(str(ex.get('action')))} "
                    f"{format_json_inline(ex.get('arguments', {}))}",
                    bg_color="#14211d",
                    border_color="#235243",
                    indent=12,
                    auto_scroll=True,
                )

        tone = "success" if result.status == "success" else "working"
        if result.status in {"blocked", "cost_limit", "step_limit", "failed"}:
            tone = "failure"
            self._restore_last_attachment()
        else:
            self._last_sent_attachment = None
        self._set_status(f"VLM: {result.status}", tone)
        self.live_phase_label.setText(f"Aktualny proces: zakończono ({result.status})")
        self._append_chat(
            f"VLM ({result.status})",
            result.final_text,
            kind="vlm" if result.status == "success" else "error",
        )
        self._last_trace_path = result.trace_path
        if result.trace_path:
            self.last_trace_label.setText(f"Ślad: {result.trace_path.name}")
            self.open_trace_btn.setEnabled(True)

    def _on_worker_error(self, error_msg: str) -> None:
        self._set_controls_enabled(True)
        self._run_started_perf = None
        self._restore_last_attachment()
        self._set_status("Błąd wykonania", "failure")
        self.live_phase_label.setText("Aktualny proces: wystąpił błąd")
        self._append_chat("Błąd systemowy", error_msg, kind="error")

    def closeEvent(self, event: Any) -> None:
        if hasattr(self, "mcp_page"):
            self.mcp_page.shutdown()
        super().closeEvent(event)


def run_gui() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    app.exec()


if __name__ == "__main__":
    run_gui()
