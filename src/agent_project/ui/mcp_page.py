"""Zakładka zarządzania i testowania lokalnego serwera MCP (loomvault-mcp)."""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_project.mcp_server import (
    MCP_SERVER_NAME,
    build_mcp_client_config,
    create_mcp_server,
)
from agent_project.tools import DEFAULT_INBOX_DIR, TOOL_SPECS
from agent_project.ui.icon_utils import icon_size, svg_icon

_DEFAULT_TOOL_ARGS: dict[str, dict[str, Any]] = {
    "list_vault_notes": {},
    "read_vault_note": {"filename": "LoomVault_Docs/Protokol_MCP.md"},
    "search_vault_notes": {"query": "MCP"},
    "create_vault_note": {
        "filename": "LoomVault_Docs/Nowa_Notatka_MCP.md",
        "content": "# Nowa notatka z MCP\n\nPrzykładowa treść.",
    },
    "append_vault_section": {
        "filename": "LoomVault_Docs/Protokol_MCP.md",
        "heading": "Test z zakładki MCP",
        "content": "Sekcja dopisana przez tester MCP.",
    },
    "delete_vault_note": {"filename": "LoomVault_Docs/Nowa_Notatka_MCP.md"},
    "create_vault_folder": {"folder_path": "Nowa_Baza_MCP"},
    "list_inbox_notes": {},
    "read_inbox_note": {"filename": "nowa_notatka_wyklad.txt"},
}

_CATEGORY_STYLE: dict[str, tuple[str, str, str]] = {
    "read_only": ("#22ff7a", "#0c2416", "#00b84c"),
    "reversible_write": ("#fcd34d", "#332813", "#6b501e"),
    "sensitive": ("#fca5a5", "#2d191e", "#6b2d3c"),
}


def _badge_style(fg: str, bg: str, border: str) -> str:
    return (
        f"color: {fg}; background-color: {bg}; border: 1px solid {border};"
        "border-radius: 10px; padding: 2px 9px; font-size: 10.5px; font-weight: 600;"
    )


def _format_mcp_result(raw: Any) -> str:
    """Konwertuje wynik `MCPServer.call_tool(...)` na czytelny JSON / tekst."""
    try:
        if isinstance(raw, tuple) and len(raw) >= 1:
            primary = raw[1] if len(raw) >= 2 and isinstance(raw[1], dict) else raw[0]
            return _format_mcp_result(primary)
        if isinstance(raw, list) and raw and hasattr(raw[0], "text"):
            parts = []
            for block in raw:
                txt = getattr(block, "text", str(block))
                try:
                    parts.append(json.loads(txt))
                except Exception:
                    parts.append(txt)
            payload = parts[0] if len(parts) == 1 else parts
            return json.dumps(payload, ensure_ascii=False, indent=2)
        if isinstance(raw, (dict, list)):
            return json.dumps(raw, ensure_ascii=False, indent=2)
        return str(raw)
    except Exception:
        return repr(raw)


class McpServerPage(QWidget):
    """Kompletna zakładka UI dla serwera Model Context Protocol (MCP)."""

    vault_changed = Signal()

    def __init__(
        self,
        vault_dir: Path,
        inbox_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vault_dir = vault_dir.resolve()
        self._inbox_dir = (inbox_dir or DEFAULT_INBOX_DIR).resolve()
        self._process: QProcess | None = None

        self._build_ui()
        self._refresh_config_view()
        self._on_tool_selected()

    # ------------------------------------------------------------------
    # Budowa interfejsu
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        root.addWidget(self._build_header_card())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_column())
        splitter.addWidget(self._build_right_column())
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 6)
        root.addWidget(splitter, stretch=1)

    def _build_header_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        ico = QLabel()
        ico.setPixmap(svg_icon("plug", "#00e65c", 20).pixmap(20, 20))
        top_row.addWidget(ico)

        title = QLabel(f"Serwer MCP — {MCP_SERVER_NAME}")
        title.setProperty("class", "sectionTitle")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #f4f5f9;")
        top_row.addWidget(title)

        self.status_badge = QLabel("Zatrzymany")
        self.status_badge.setStyleSheet(_badge_style("#b4bad0", "#1b1e26", "#2f3442"))
        top_row.addWidget(self.status_badge)
        top_row.addStretch()

        self.toggle_server_btn = QPushButton("Uruchom serwer (stdio)")
        self.toggle_server_btn.setIcon(svg_icon("play", "#ffffff", 14))
        self.toggle_server_btn.setIconSize(icon_size(14))
        self.toggle_server_btn.setProperty("class", "primary")
        self.toggle_server_btn.clicked.connect(self._toggle_server_process)
        top_row.addWidget(self.toggle_server_btn)

        self.self_test_btn = QPushButton("Sprawdź narzędzia (Test MCP)")
        self.self_test_btn.setIcon(svg_icon("badge-check", "#39ff88", 14))
        self.self_test_btn.setIconSize(icon_size(14))
        self.self_test_btn.setProperty("class", "secondary")
        self.self_test_btn.clicked.connect(self._run_self_test)
        top_row.addWidget(self.self_test_btn)

        self.copy_cmd_btn = QPushButton("Kopiuj polecenie")
        self.copy_cmd_btn.setIcon(svg_icon("scroll-text", "#dbe0ee", 14))
        self.copy_cmd_btn.setIconSize(icon_size(14))
        self.copy_cmd_btn.setProperty("class", "secondary")
        self.copy_cmd_btn.clicked.connect(self._copy_cli_command)
        top_row.addWidget(self.copy_cmd_btn)

        layout.addLayout(top_row)

        # Wiersz KPI
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(8)
        read_only_count = sum(
            1 for s in TOOL_SPECS.values() if s.category == "read_only"
        )
        write_count = sum(
            1 for s in TOOL_SPECS.values() if s.category == "reversible_write"
        )
        sensitive_count = sum(
            1 for s in TOOL_SPECS.values() if s.category == "sensitive"
        )
        self.kpi_transport = self._create_kpi(kpi_row, "TRANSPORT", "stdio")
        self.kpi_tools = self._create_kpi(kpi_row, "NARZĘDZIA", str(len(TOOL_SPECS)))
        self.kpi_ro = self._create_kpi(kpi_row, "READ-ONLY", str(read_only_count))
        self.kpi_rw = self._create_kpi(
            kpi_row, "ZAPIS / SENSITIVE", f"{write_count} / {sensitive_count}"
        )
        layout.addLayout(kpi_row)

        # Aktywne ścieżki
        self.paths_label = QLabel()
        self.paths_label.setWordWrap(True)
        self.paths_label.setStyleSheet(
            "color: #8f96aa; font-size: 11.5px; font-family: 'Cascadia Code', Consolas, monospace;"
        )
        layout.addWidget(self.paths_label)

        return card

    def _create_kpi(self, parent_layout: QHBoxLayout, label: str, value: str) -> QLabel:
        box = QFrame()
        box.setProperty("class", "kpiCard")
        box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)

        lbl = QLabel(label)
        lbl.setProperty("class", "kpiLabel")
        val = QLabel(value)
        val.setProperty("class", "kpiValue")
        lay.addWidget(lbl)
        lay.addWidget(val)
        parent_layout.addWidget(box)
        return val

    def _build_left_column(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Karta 1: Lista narzędzi MCP
        tools_card = QFrame()
        tools_card.setProperty("class", "card")
        t_layout = QVBoxLayout(tools_card)
        t_layout.setContentsMargins(14, 14, 14, 14)
        t_layout.setSpacing(10)

        t_header = QHBoxLayout()
        t_ico = QLabel()
        t_ico.setPixmap(svg_icon("wrench", "#fcd34d", 16).pixmap(16, 16))
        t_header.addWidget(t_ico)
        t_title = QLabel(f"Udostępnione narzędzia ({len(TOOL_SPECS)})")
        t_title.setProperty("class", "sectionTitle")
        t_header.addWidget(t_title)
        t_header.addStretch()
        t_layout.addLayout(t_header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        inner = QWidget()
        inner.setStyleSheet("background: transparent;")
        inner_lay = QVBoxLayout(inner)
        inner_lay.setContentsMargins(0, 0, 4, 0)
        inner_lay.setSpacing(7)

        for spec in TOOL_SPECS.values():
            inner_lay.addWidget(self._build_tool_card(spec))
        inner_lay.addStretch(1)
        scroll.setWidget(inner)
        t_layout.addWidget(scroll, stretch=1)
        layout.addWidget(tools_card, stretch=3)

        # Karta 2: Konfiguracja JSON dla klientów MCP
        cfg_card = QFrame()
        cfg_card.setProperty("class", "card")
        c_layout = QVBoxLayout(cfg_card)
        c_layout.setContentsMargins(14, 14, 14, 14)
        c_layout.setSpacing(8)

        c_header = QHBoxLayout()
        c_ico = QLabel()
        c_ico.setPixmap(svg_icon("settings", "#b4bad0", 15).pixmap(15, 15))
        c_header.addWidget(c_ico)
        c_title = QLabel("Konfiguracja klienta MCP (JSON)")
        c_title.setProperty("class", "sectionTitle")
        c_header.addWidget(c_title)
        c_header.addStretch()

        self.copy_json_btn = QPushButton("Kopiuj JSON")
        self.copy_json_btn.setIcon(svg_icon("scroll-text", "#dbe0ee", 13))
        self.copy_json_btn.setIconSize(icon_size(13))
        self.copy_json_btn.setProperty("class", "secondary")
        self.copy_json_btn.clicked.connect(self._copy_client_json)
        c_header.addWidget(self.copy_json_btn)
        c_layout.addLayout(c_header)

        self.config_view = QTextEdit()
        self.config_view.setReadOnly(True)
        self.config_view.setMaximumHeight(165)
        self.config_view.setStyleSheet(
            "QTextEdit { background-color: #141518; color: #dbe0ee; border: 1px solid #282a31; "
            "border-radius: 7px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 11.5px; }"
        )
        c_layout.addWidget(self.config_view)
        layout.addWidget(cfg_card, stretch=1)

        return panel

    def _build_tool_card(self, spec: Any) -> QFrame:
        card = QFrame()
        card.setProperty("class", "subCard")
        card.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        name_lbl = QLabel(spec.name)
        name_lbl.setStyleSheet(
            "color: #f4f5f9; font-weight: 700; font-size: 12.5px; "
            "font-family: 'Cascadia Code', Consolas, monospace;"
        )
        top.addWidget(name_lbl)

        fg, bg, border = _CATEGORY_STYLE.get(
            spec.category, ("#b4bad0", "#1b1e26", "#2f3442")
        )
        cat_pill = QLabel(spec.category)
        cat_pill.setStyleSheet(_badge_style(fg, bg, border))
        top.addWidget(cat_pill)
        top.addStretch()

        fields = list(spec.args_model.model_fields.keys())
        args_lbl = QLabel(f"({', '.join(fields)})" if fields else "()")
        args_lbl.setStyleSheet(
            "color: #7c8296; font-size: 11px; font-family: 'Cascadia Code', Consolas, monospace;"
        )
        top.addWidget(args_lbl)
        lay.addLayout(top)

        desc_lbl = QLabel(spec.description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("color: #9ea4b8; font-size: 11.5px;")
        lay.addWidget(desc_lbl)

        def _on_press(event: Any, tool_name: str = spec.name) -> None:
            if event.button() == Qt.MouseButton.LeftButton:
                self._select_tool_in_tester(tool_name)

        card.mousePressEvent = _on_press  # type: ignore[method-assign]
        return card

    def _build_right_column(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        # Karta 1: Interaktywny tester narzędzia
        tester_card = QFrame()
        tester_card.setProperty("class", "card")
        t_layout = QVBoxLayout(tester_card)
        t_layout.setContentsMargins(14, 14, 14, 14)
        t_layout.setSpacing(8)

        header = QHBoxLayout()
        ico = QLabel()
        ico.setPixmap(svg_icon("flask-conical", "#39ff88", 16).pixmap(16, 16))
        header.addWidget(ico)
        title = QLabel("Interaktywny tester narzędzia")
        title.setProperty("class", "sectionTitle")
        header.addWidget(title)
        header.addStretch()
        t_layout.addLayout(header)

        pick_row = QHBoxLayout()
        pick_row.setSpacing(8)
        self.tool_combo = QComboBox()
        for name in TOOL_SPECS:
            self.tool_combo.addItem(name, name)
        self.tool_combo.currentIndexChanged.connect(self._on_tool_selected)
        pick_row.addWidget(self.tool_combo, stretch=1)

        self.call_tool_btn = QPushButton("Wywołaj narzędzie MCP")
        self.call_tool_btn.setIcon(svg_icon("play", "#ffffff", 13))
        self.call_tool_btn.setIconSize(icon_size(13))
        self.call_tool_btn.setProperty("class", "primary")
        self.call_tool_btn.clicked.connect(self._invoke_selected_tool)
        pick_row.addWidget(self.call_tool_btn)
        t_layout.addLayout(pick_row)

        args_lbl = QLabel("Argumenty JSON:")
        args_lbl.setStyleSheet("color: #9ea4b8; font-size: 11.5px; font-weight: 600;")
        t_layout.addWidget(args_lbl)

        self.args_input = QTextEdit()
        self.args_input.setMaximumHeight(105)
        self.args_input.setStyleSheet(
            "QTextEdit { background-color: #141518; color: #dbe0ee; border: 1px solid #282a31; "
            "border-radius: 7px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 12px; }"
        )
        t_layout.addWidget(self.args_input)

        res_lbl = QLabel("Odpowiedź serwera MCP:")
        res_lbl.setStyleSheet("color: #9ea4b8; font-size: 11.5px; font-weight: 600;")
        t_layout.addWidget(res_lbl)

        self.result_view = QTextEdit()
        self.result_view.setReadOnly(True)
        self.result_view.setPlaceholderText("Odpowiedź JSON...")
        self.result_view.setStyleSheet(
            "QTextEdit { background-color: #141518; color: #e6e8f0; border: 1px solid #282a31; "
            "border-radius: 7px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 11.5px; }"
        )
        t_layout.addWidget(self.result_view, stretch=1)
        layout.addWidget(tester_card, stretch=3)

        # Karta 2: Log procesu stdio / diagnostyka
        log_card = QFrame()
        log_card.setProperty("class", "card")
        l_layout = QVBoxLayout(log_card)
        l_layout.setContentsMargins(14, 14, 14, 14)
        l_layout.setSpacing(8)

        l_header = QHBoxLayout()
        l_ico = QLabel()
        l_ico.setPixmap(svg_icon("scroll-text", "#22ff7a", 15).pixmap(15, 15))
        l_header.addWidget(l_ico)
        l_title = QLabel("Log serwera i diagnostyki")
        l_title.setProperty("class", "sectionTitle")
        l_header.addWidget(l_title)
        l_header.addStretch()

        clear_btn = QPushButton("Wyczyść log")
        clear_btn.setProperty("class", "secondary")
        clear_btn.clicked.connect(lambda: self.log_view.clear())
        l_header.addWidget(clear_btn)
        l_layout.addLayout(l_header)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("Brak wpisów.")
        self.log_view.setStyleSheet(
            "QTextEdit { background-color: #141518; color: #c4c9da; border: 1px solid #282a31; "
            "border-radius: 7px; font-family: 'Cascadia Code', Consolas, monospace; font-size: 11.5px; }"
        )
        l_layout.addWidget(self.log_view, stretch=1)
        layout.addWidget(log_card, stretch=2)

        return panel

    # ------------------------------------------------------------------
    # Publiczne API (synchronizacja z głównym oknem)
    # ------------------------------------------------------------------
    def set_directories(
        self, vault_dir: Path, inbox_dir: Path | None = None
    ) -> None:
        self._vault_dir = vault_dir.resolve()
        if inbox_dir is not None:
            self._inbox_dir = inbox_dir.resolve()
        self._refresh_config_view()

    def is_server_running(self) -> bool:
        return (
            self._process is not None
            and self._process.state() != QProcess.ProcessState.NotRunning
        )

    def stop_server(self) -> None:
        if self._process is None:
            return
        if self._process.state() != QProcess.ProcessState.NotRunning:
            self._append_log("Zatrzymywanie procesu serwera MCP...")
            self._process.terminate()
            if not self._process.waitForFinished(1500):
                self._process.kill()
                self._process.waitForFinished(500)
        self._update_server_badge("Zatrzymany", "#b4bad0", "#1b1e26", "#2f3442")
        self.toggle_server_btn.setText("Uruchom serwer (stdio)")
        self.toggle_server_btn.setIcon(svg_icon("play", "#ffffff", 14))

    def shutdown(self) -> None:
        self.stop_server()

    # ------------------------------------------------------------------
    # Logika serwera stdio, testów i konfiguracji
    # ------------------------------------------------------------------
    def _refresh_config_view(self) -> None:
        self.paths_label.setText(
            f"Vault: {self._vault_dir}    |    Inbox: {self._inbox_dir}"
        )
        cfg = build_mcp_client_config(
            vault_dir=self._vault_dir,
            inbox_dir=self._inbox_dir,
        )
        self.config_view.setPlainText(json.dumps(cfg, ensure_ascii=False, indent=2))

    def _select_tool_in_tester(self, tool_name: str) -> None:
        idx = self.tool_combo.findData(tool_name)
        if idx >= 0:
            self.tool_combo.setCurrentIndex(idx)

    def _on_tool_selected(self) -> None:
        tool_name = self.tool_combo.currentData()
        template = _DEFAULT_TOOL_ARGS.get(str(tool_name), {})
        self.args_input.setPlainText(
            json.dumps(template, ensure_ascii=False, indent=2)
        )

    def _confirm_sensitive(self, tool_name: str, args: dict[str, Any]) -> bool:
        target = args.get("filename", "")
        reply = QMessageBox.question(
            self,
            "Potwierdzenie operacji wrażliwej (MCP)",
            f"Czy na pewno chcesz wywołać '{tool_name}' dla:\n{target}?\n\n"
            "Ta operacja usunie plik z bazy wiedzy.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _invoke_selected_tool(self) -> None:
        tool_name = str(self.tool_combo.currentData() or "")
        if not tool_name:
            return
        raw_text = self.args_input.toPlainText().strip() or "{}"
        try:
            args = json.loads(raw_text)
        except json.JSONDecodeError as err:
            self.result_view.setPlainText(f"Błąd składni JSON argumentów: {err}")
            self._append_log(f"[tester] Nieprawidłowy JSON dla {tool_name}: {err}")
            return
        if not isinstance(args, dict):
            self.result_view.setPlainText("Argumenty muszą być obiektem JSON ({...}).")
            return

        server = create_mcp_server(
            vault_dir=self._vault_dir,
            inbox_dir=self._inbox_dir,
            confirmation_handler=self._confirm_sensitive,
        )
        try:
            result = asyncio.run(server.call_tool(tool_name, args))
            formatted = _format_mcp_result(result)
            self.result_view.setPlainText(formatted)
            self._append_log(f"[tester] Wywołano {tool_name}({json.dumps(args, ensure_ascii=False)})")
            if tool_name in {
                "create_vault_folder",
                "create_vault_note",
                "append_vault_section",
                "delete_vault_note",
            }:
                self.vault_changed.emit()
        except Exception as err:
            self.result_view.setPlainText(f"Błąd wywołania MCP: {err}")
            self._append_log(f"[tester] BŁĄD {tool_name}: {err}")

    def _run_self_test(self) -> None:
        server = create_mcp_server(
            vault_dir=self._vault_dir,
            inbox_dir=self._inbox_dir,
            confirmation_handler=None,
        )
        try:

            async def _audit() -> dict[str, Any]:
                tools = await server.list_tools()
                vault_res = await server.call_tool("list_vault_notes", {})
                inbox_res = await server.call_tool("list_inbox_notes", {})
                blocked = await server.call_tool(
                    "delete_vault_note", {"filename": "__mcp_safety_probe__.md"}
                )
                return {
                    "tools_count": len(tools),
                    "tool_names": [t.name for t in tools],
                    "list_vault_notes": _format_mcp_result(vault_res),
                    "list_inbox_notes": _format_mcp_result(inbox_res),
                    "delete_guard_blocked": "confirmation_required" in str(blocked),
                }

            report = asyncio.run(_audit())
            self._append_log(
                f"[self-test] OK — narzędzia: {report['tools_count']} "
                f"({', '.join(report['tool_names'])}); "
                f"bramka delete_vault_note: {'TAK' if report['delete_guard_blocked'] else 'NIE'}"
            )
            self.result_view.setPlainText(
                json.dumps(
                    {
                        "status": "ok" if report["delete_guard_blocked"] else "warning",
                        "server": MCP_SERVER_NAME,
                        "tools_count": report["tools_count"],
                        "tool_names": report["tool_names"],
                        "delete_guard_enforced": report["delete_guard_blocked"],
                        "vault_notes_preview": json.loads(report["list_vault_notes"])
                        if report["list_vault_notes"].startswith("{")
                        else report["list_vault_notes"],
                        "inbox_notes_preview": json.loads(report["list_inbox_notes"])
                        if report["list_inbox_notes"].startswith("{")
                        else report["list_inbox_notes"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        except Exception as err:
            self._append_log(f"[self-test] BŁĄD: {err}")
            self.result_view.setPlainText(f"Błąd testu MCP: {err}")

    def _toggle_server_process(self) -> None:
        if self.is_server_running():
            self.stop_server()
            return

        proc = QProcess(self)
        proc.setProgram(sys.executable)
        proc.setArguments(
            [
                "-m",
                "agent_project.mcp_server",
                "--vault-dir",
                str(self._vault_dir),
                "--inbox-dir",
                str(self._inbox_dir),
            ]
        )
        proc.readyReadStandardOutput.connect(self._on_stdout_ready)
        proc.readyReadStandardError.connect(self._on_stderr_ready)
        proc.finished.connect(self._on_process_finished)
        proc.errorOccurred.connect(self._on_process_error)
        self._process = proc

        self._append_log(
            f"[stdio] Uruchamianie: {sys.executable} -m agent_project.mcp_server "
            f"--vault-dir \"{self._vault_dir}\" --inbox-dir \"{self._inbox_dir}\""
        )
        proc.start()
        if proc.waitForStarted(2000):
            self._update_server_badge("Działa (stdio)", "#00e65c", "#132a24", "#1f5948")
            self.toggle_server_btn.setText("Zatrzymaj serwer")
            self.toggle_server_btn.setIcon(svg_icon("x-circle", "#ffffff", 14))
            self._append_log(
                f"[stdio] Serwer nasłuchuje na stdin/stdout (PID: {proc.processId()})."
            )
        else:
            self._update_server_badge("Błąd startu", "#fca5a5", "#2d191e", "#6b2d3c")
            self._append_log(f"[stdio] Nie udało się uruchomić: {proc.errorString()}")

    def _on_stdout_ready(self) -> None:
        if self._process is None:
            return
        data = bytes(self._process.readAllStandardOutput().data()).decode(
            "utf-8", errors="replace"
        )
        if data.strip():
            self._append_log(f"[stdout] {data.strip()}")

    def _on_stderr_ready(self) -> None:
        if self._process is None:
            return
        data = bytes(self._process.readAllStandardError().data()).decode(
            "utf-8", errors="replace"
        )
        if data.strip():
            self._append_log(f"[stderr] {data.strip()}")

    def _on_process_finished(self, exit_code: int, _status: Any) -> None:
        self._append_log(f"[stdio] Proces zakończony (kod wyjścia: {exit_code}).")
        self._update_server_badge("Zatrzymany", "#b4bad0", "#1b1e26", "#2f3442")
        self.toggle_server_btn.setText("Uruchom serwer (stdio)")
        self.toggle_server_btn.setIcon(svg_icon("play", "#ffffff", 14))

    def _on_process_error(self, _error: Any) -> None:
        if self._process is None:
            return
        self._append_log(f"[stdio] Błąd procesu: {self._process.errorString()}")
        self._update_server_badge("Błąd", "#fca5a5", "#2d191e", "#6b2d3c")

    def _update_server_badge(
        self, text: str, fg: str, bg: str, border: str
    ) -> None:
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(_badge_style(fg, bg, border))

    def _copy_cli_command(self) -> None:
        cmd = (
            f'uv run --no-sync python -m agent_project.mcp_server '
            f'--vault-dir "{self._vault_dir}" --inbox-dir "{self._inbox_dir}"'
        )
        QApplication.clipboard().setText(cmd)
        self._append_log(f"[schowek] Skopiowano polecenie CLI: {cmd}")

    def _copy_client_json(self) -> None:
        QApplication.clipboard().setText(self.config_view.toPlainText())
        self._append_log("[schowek] Skopiowano konfigurację JSON klienta MCP.")

    def _append_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_view.append(f"[{ts}] {message}")
