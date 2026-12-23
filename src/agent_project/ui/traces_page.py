"""Zakładka Analiza i cache: inspektor wykonania na żywo, cache RAG oraz historia traces/*.jsonl."""

import html
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_project.rag import DEFAULT_INDEX_DIR, INDEX_DB_NAME
from agent_project.ui.chat_view import ChatViewWidget
from agent_project.ui.helpers import format_size
from agent_project.ui.icon_utils import icon_size, svg_html_img, svg_icon
from agent_project.ui.rich_text import (
    apply_rich_document_css,
    code_pill,
    format_json_inline,
    render_rich_markdown,
)
from agent_project.ui.trace_utils import list_trace_files, parse_trace_file


def _create_kpi_card(
    parent_layout: QHBoxLayout, label_text: str, value_text: str
) -> QLabel:
    card = QFrame()
    card.setProperty("class", "kpiCard")
    box = QVBoxLayout(card)
    box.setContentsMargins(10, 7, 10, 7)
    box.setSpacing(2)

    lbl = QLabel(label_text)
    lbl.setStyleSheet("color: #8b92a8; font-size: 9px; font-weight: 700;")
    val = QLabel(value_text)
    val.setStyleSheet("color: #f1f3f9; font-size: 14px; font-weight: 700;")
    box.addWidget(lbl)
    box.addWidget(val)
    parent_layout.addWidget(card)
    return val


class TracesPage(QWidget):
    """Zakładka przeniesionego inspektora pracy na żywo, stanu cache RAG i historii śladów."""

    clear_cache_requested = Signal()

    def __init__(self, traces_dir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.traces_dir = traces_dir
        self._current_trace_path: Path | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        # Przełącznik widoku: Inspektor na żywo & Cache | Historia śladów
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)
        self.tab_live_btn = QPushButton("Analiza na żywo i cache")
        self.tab_live_btn.setProperty("class", "modeBtn")
        self.tab_live_btn.setCheckable(True)
        self.tab_live_btn.setChecked(True)
        self.tab_live_btn.clicked.connect(lambda: self._switch_subpage(0))
        top_bar.addWidget(self.tab_live_btn)

        self.tab_hist_btn = QPushButton("Historia śladów (JSONL)")
        self.tab_hist_btn.setProperty("class", "modeBtn")
        self.tab_hist_btn.setCheckable(True)
        self.tab_hist_btn.clicked.connect(lambda: self._switch_subpage(1))
        top_bar.addWidget(self.tab_hist_btn)

        grp = QButtonGroup(self)
        grp.setExclusive(True)
        grp.addButton(self.tab_live_btn)
        grp.addButton(self.tab_hist_btn)
        top_bar.addStretch()

        self.cache_status_lbl = QLabel("Cache RAG: sprawdzanie...")
        self.cache_status_lbl.setStyleSheet("font-size: 12px; color: #8c96ad;")
        top_bar.addWidget(self.cache_status_lbl)

        clear_cache_btn = QPushButton("Wyczyść cache RAG")
        clear_cache_btn.setIcon(svg_icon("trash-2", "#dbe0ee", 13))
        clear_cache_btn.setIconSize(icon_size(13))
        clear_cache_btn.setProperty("class", "secondary")
        clear_cache_btn.clicked.connect(self._on_clear_cache_clicked)
        top_bar.addWidget(clear_cache_btn)
        layout.addLayout(top_bar)

        self.sub_stack = QStackedWidget()
        self.sub_stack.addWidget(self._build_live_page())
        self.sub_stack.addWidget(self._build_history_page())
        layout.addWidget(self.sub_stack, stretch=1)

        self.refresh_cache_status()

    def _switch_subpage(self, index: int) -> None:
        self.sub_stack.setCurrentIndex(index)
        if index == 0:
            self.tab_live_btn.setChecked(True)
            self.refresh_cache_status()
        else:
            self.tab_hist_btn.setChecked(True)
            self.refresh_list()

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        self.kpi_steps = _create_kpi_card(kpi_row, "KROKI", "0 / 12")
        self.kpi_tokens = _create_kpi_card(kpi_row, "TOKENY", "0")
        self.kpi_cost = _create_kpi_card(kpi_row, "KOSZT", "$0.0000")
        self.kpi_latency = _create_kpi_card(kpi_row, "CZAS", "0 ms")
        layout.addLayout(kpi_row)

        process_box = QFrame()
        process_box.setProperty("class", "subCard")
        p_layout = QVBoxLayout(process_box)
        p_layout.setContentsMargins(12, 9, 12, 10)
        p_layout.setSpacing(6)
        self.live_phase_label = QLabel("Aktualny proces: bezczynny (gotowy)")
        self.live_phase_label.setWordWrap(True)
        self.live_phase_label.setStyleSheet(
            "font-size: 12px; color: #5cff9d; font-weight: 600;"
        )
        p_layout.addWidget(self.live_phase_label)

        self.live_progress = QProgressBar()
        self.live_progress.setRange(0, 100)
        self.live_progress.setValue(0)
        self.live_progress.setTextVisible(False)
        self.live_progress.setFixedHeight(7)
        self.live_progress.setStyleSheet(
            "QProgressBar { background-color: #12151d; border: 1px solid #2b3146; "
            "border-radius: 3px; } "
            "QProgressBar::chunk { background-color: #00e65c; border-radius: 3px; }"
        )
        p_layout.addWidget(self.live_progress)
        layout.addWidget(process_box)

        self.trace_view = ChatViewWidget(parent=self)
        self.trace_view.set_welcome_html(
            "<div style='color:#8d919e; line-height:1.55;'>"
            "Tutaj trafiają szczegółowe kroki agenta, decyzje grafu RAG, "
            "kontrole bezpieczeństwa VLM oraz zapis śladu "
            f"{code_pill('traces/*.jsonl')}.</div>"
        )
        layout.addWidget(self.trace_view, stretch=1)

        footer = QHBoxLayout()
        self.last_trace_label = QLabel("Ślad: brak uruchomienia")
        self.last_trace_label.setProperty("class", "muted")
        footer.addWidget(self.last_trace_label, stretch=1)

        self.open_trace_btn = QPushButton("Pokaż zapisany ślad JSONL")
        self.open_trace_btn.setProperty("class", "secondary")
        self.open_trace_btn.setEnabled(False)
        footer.addWidget(self.open_trace_btn)
        layout.addLayout(footer)
        return page

    def _build_history_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)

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
        refresh_btn.clicked.connect(self.refresh_list)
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
        self.trace_mode_pretty.clicked.connect(self.render_selected)
        header.addWidget(self.trace_mode_pretty)

        self.trace_mode_raw = QPushButton("Surowy JSONL")
        self.trace_mode_raw.setProperty("class", "secondary")
        self.trace_mode_raw.setCheckable(True)
        self.trace_mode_raw.clicked.connect(self.render_selected)
        header.addWidget(self.trace_mode_raw)

        trace_btn_group = QButtonGroup(self)
        trace_btn_group.setExclusive(True)
        trace_btn_group.addButton(self.trace_mode_pretty)
        trace_btn_group.addButton(self.trace_mode_raw)
        right_layout.addLayout(header)

        t_kpi_row = QHBoxLayout()
        t_kpi_row.setSpacing(8)
        self.hist_kpi_status = _create_kpi_card(t_kpi_row, "STATUS", "-")
        self.hist_kpi_steps = _create_kpi_card(t_kpi_row, "KROKI", "-")
        self.hist_kpi_tokens = _create_kpi_card(t_kpi_row, "TOKENY", "-")
        self.hist_kpi_cost = _create_kpi_card(t_kpi_row, "KOSZT", "-")
        self.hist_kpi_latency = _create_kpi_card(t_kpi_row, "CZAS", "-")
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

    def refresh_cache_status(self) -> None:
        db_path = DEFAULT_INDEX_DIR / INDEX_DB_NAME
        if db_path.exists():
            size_str = format_size(db_path.stat().st_size)
            self.cache_status_lbl.setText(f"Indeks SQLite: {size_str}")
        else:
            self.cache_status_lbl.setText("Indeks SQLite: pusty")

    def _on_clear_cache_clicked(self) -> None:
        db_path = DEFAULT_INDEX_DIR / INDEX_DB_NAME
        db_path.unlink(missing_ok=True)
        self.refresh_cache_status()
        self.clear_cache_requested.emit()

    def open_trace(self, trace_path: Path) -> None:
        """Otwiera wskazany plik śladu w zakładce historii JSONL."""
        self._current_trace_path = trace_path
        self._switch_subpage(1)
        self.render_selected()

    def refresh_list(self) -> None:
        self.traces_list.clear()
        files = list_trace_files(self.traces_dir)
        if not files:
            empty_item = QListWidgetItem("(brak zapisanych śladów)")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.traces_list.addItem(empty_item)
            return

        for f in files:
            ts = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            item = QListWidgetItem(f"{f.name}\n{ts} - {format_size(f.stat().st_size)}")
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
        self.render_selected()

    def render_selected(self) -> None:
        path = self._current_trace_path
        if not path or not path.exists():
            return
        self.trace_detail_title.setText(f"Ślad: {path.name}")
        summary = parse_trace_file(path)

        if summary.success is True:
            self.hist_kpi_status.setText("Sukces")
            self.hist_kpi_status.setStyleSheet(
                "font-size: 14px; font-weight: 700; color: #00e65c;"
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
                "<div style='color:#5cff9d; font-size:11px; font-weight:700; margin-bottom:2px;'>CEL</div>"
                f"<div style='color:#f1f3f9; font-size:13px;'>{html.escape(summary.goal)}</div>",
                bg_color="#0c2015",
                border_color="#00a846",
            )

        tool_ico = svg_html_img("wrench", "#22ff7a", 13)
        eye_ico = svg_html_img("eye", "#39ff88", 13)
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
                    meta += f" | tok: {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)}"
                if usage.get("cost"):
                    meta += f" | ${float(usage['cost']):.5f}"
                part = (
                    f"<div><b style='color:#5cff9d;'>KROK {step}</b> "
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
                    part, bg_color="#181c28", border_color="#354057"
                )
            elif ev_type == "tool_observation":
                obs_html = render_rich_markdown(str(payload.get("observation") or ""))
                t_name = str(payload.get("tool_name") or "")
                self.trace_pretty_view.add_card_html(
                    f"<div style='margin-bottom:4px;'><span style='color:#39ff88; font-size:11px; font-weight:700;'>"
                    f"{eye_ico} OBSERWACJA</span> {code_pill(t_name)}</div>{obs_html}",
                    bg_color="#13221d",
                    border_color="#235243",
                    indent=18,
                )
            elif ev_type == "policy_check":
                allowed = bool(payload.get("allowed", True))
                color = "#39ff88" if allowed else "#fca5a5"
                bg = "#13221d" if allowed else "#2a191e"
                border = "#235243" if allowed else "#6b2d3c"
                label = (
                    "POLITYKA OK"
                    if allowed
                    else f"ZABLOKOWANO ({payload.get('blocked_by')})"
                )
                self.trace_pretty_view.add_card_html(
                    f"<span style='color:{color}; font-size:11px; font-weight:700;'>"
                    f"{shield_ico} {html.escape(label)}</span> - "
                    f"{html.escape(str(payload.get('reason') or ''))}",
                    bg_color=bg,
                    border_color=border,
                    indent=18,
                )
            elif ev_type.startswith("rag_"):
                self.trace_pretty_view.add_card_html(
                    f"<b style='color:#22ff7a;'>{html.escape(ev_type)}</b> "
                    f"{format_json_inline(payload)}",
                    bg_color="#0c2015",
                    border_color="#00a846",
                )
            elif ev_type == "goal_completed":
                ok = payload.get("success")
                color = "#00e65c" if ok else "#f87171"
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
