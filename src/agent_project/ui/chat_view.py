"""Widok czatu oparty o prawdziwe zaokrąglone dymki QFrame (bez ostrych prostokątów QTextEdit)."""

import html
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QScrollArea,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from agent_project.file_extract import is_supported_attachment
from agent_project.ui.rich_text import render_rich_markdown

NOTE_MIME_TYPE = "application/x-loomvault-note"

_BUBBLE_STYLES: dict[str, tuple[str, str, str]] = {
    # (kolor nagłówka, tło dymka, obramowanie dymka)
    "user": ("#22ff7a", "#0c2015", "#00a846"),
    "agent": ("#5cff9d", "#0d2116", "#00a846"),
    "rag": ("#22ff7a", "#0c2015", "#00a846"),
    "vlm": ("#39ff88", "#142420", "#235243"),
    "system": ("#39ff88", "#15231f", "#245245"),
    "error": ("#fca5a5", "#29191d", "#6b2d3c"),
}


class ChatViewWidget(QScrollArea):
    """Przewijany czat z prawdziwymi zaokrąglonymi dymkami i tooltipami źródeł."""

    source_clicked = Signal(str)
    note_dropped = Signal(str)
    file_dropped = Signal(object)

    def __init__(
        self,
        parent: QWidget | None = None,
        note_resolver: Callable[[], set[str]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._note_resolver = note_resolver
        self.setAcceptDrops(True)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet(
            """
            QScrollArea {
                background-color: #141518;
                border: 1px solid #282a31;
                border-radius: 8px;
            }
            """
        )

        self._container = QWidget()
        self._container.setStyleSheet("background-color: #141518;")
        self._layout = QVBoxLayout(self._container)
        self._layout.setContentsMargins(16, 14, 16, 14)
        self._layout.setSpacing(12)
        self._layout.addStretch(1)
        self.setWidget(self._container)

        self._last_group_key: tuple[str, str] | None = None
        self._last_bubble_layout: QVBoxLayout | None = None
        self._plain_messages: list[str] = []

    def clear(self) -> None:
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._last_group_key = None
        self._last_bubble_layout = None
        self._plain_messages.clear()

    def set_welcome_html(self, html_content: str) -> None:
        self.clear()
        card = QFrame()
        card.setStyleSheet(
            "QFrame { background-color: #1a1b20; border: 1px solid #2b2d35; border-radius: 12px; }"
        )
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(16, 14, 16, 14)
        lbl = self._make_rich_label(html_content)
        c_layout.addWidget(lbl)
        self._layout.insertWidget(self._layout.count() - 1, card)
        self._plain_messages.append(html_content)

    def append_message(
        self,
        speaker: str,
        message: str,
        kind: str = "agent",
        *,
        image_path: Path | None = None,
        attached_file: Path | None = None,
    ) -> None:
        title_color, bg_color, border_color = _BUBBLE_STYLES.get(
            kind, _BUBBLE_STYLES["agent"]
        )
        ts = datetime.now().strftime("%H:%M:%S")
        group_key = (kind, speaker if kind != "user" else "user")

        # Kolejne wiadomości od tego samego użytkownika/nadawcy łączymy we wspólnym zaokrąglonym dymku
        if group_key == self._last_group_key and self._last_bubble_layout is not None:
            bubble_layout = self._last_bubble_layout
            divider = QFrame()
            divider.setFrameShape(QFrame.Shape.HLine)
            divider.setStyleSheet(
                f"background-color: {border_color}; border: none; max-height: 1px; margin: 2px 0;"
            )
            bubble_layout.addWidget(divider)
            ts_lbl = QLabel(ts)
            ts_lbl.setStyleSheet(
                "color: #7d8291; font-size: 10px; font-family: 'Cascadia Code', Consolas, monospace; "
                "background: transparent; border: none;"
            )
            bubble_layout.addWidget(ts_lbl)
        else:
            bubble = QFrame()
            bubble.setStyleSheet(
                f"QFrame {{ background-color: {bg_color}; border: 1px solid {border_color}; "
                f"border-radius: 12px; }}"
            )
            bubble_layout = QVBoxLayout(bubble)
            bubble_layout.setContentsMargins(14, 10, 14, 11)
            bubble_layout.setSpacing(5)

            header_lbl = QLabel(
                f"<span style='color:{title_color}; font-weight:700; font-size:12.5px;'>"
                f"{html.escape(speaker)}</span> "
                f"<span style='color:#7d8291; font-size:10.5px; font-family:Consolas, monospace;'>"
                f"{ts}</span>"
            )
            header_lbl.setStyleSheet("background: transparent; border: none;")
            bubble_layout.addWidget(header_lbl)

            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._last_group_key = group_key
            self._last_bubble_layout = bubble_layout

        body_html = render_rich_markdown(
            message, known_notes=self._current_known_notes()
        )
        body_lbl = self._make_rich_label(body_html)
        bubble_layout.addWidget(body_lbl)

        if image_path is not None and image_path.exists():
            pm = QPixmap(str(image_path))
            if not pm.isNull():
                scaled = pm.scaled(
                    380,
                    230,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                img_lbl = QLabel()
                img_lbl.setPixmap(scaled)
                img_lbl.setStyleSheet(
                    "border: 1px solid #353b4d; border-radius: 8px; padding: 2px; background: #101218;"
                )
                img_lbl.setFixedSize(scaled.width() + 6, scaled.height() + 6)
                bubble_layout.addWidget(img_lbl)

                cap_lbl = QLabel(f"{image_path.name} ({pm.width()}×{pm.height()})")
                cap_lbl.setStyleSheet(
                    "color: #8d919e; font-size: 10.5px; background: transparent; border: none;"
                )
                bubble_layout.addWidget(cap_lbl)

        if attached_file is not None and attached_file.exists():
            chip = QFrame()
            chip.setStyleSheet(
                "QFrame { background-color: #0c2015; border: 1px solid #00a846; border-radius: 6px; }"
            )
            ch_layout = QVBoxLayout(chip)
            ch_layout.setContentsMargins(8, 5, 8, 5)
            ch_lbl = QLabel(
                f"<span style='color:#22ff7a; font-weight:600; font-size:11.5px;'>"
                f"Załączony plik:</span> "
                f"<span style='color:#e6e8f0; font-size:11.5px;'>{html.escape(attached_file.name)}</span>"
            )
            ch_lbl.setStyleSheet("background: transparent; border: none;")
            ch_lbl.setToolTip(str(attached_file))
            ch_layout.addWidget(ch_lbl)
            bubble_layout.addWidget(chip)

        self._plain_messages.append(body_html)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def toHtml(self) -> str:
        """Pomocnik diagnostyczny (kompatybilny z wcześniejszymi testami smoke)."""
        return "\n".join(self._plain_messages)

    def add_card_html(
        self,
        html_content: str,
        *,
        bg_color: str = "#181c28",
        border_color: str = "#323850",
        indent: int = 0,
        auto_scroll: bool = False,
    ) -> None:
        """Dodaje pojedynczą zaokrągloną kartę HTML (np. krok lub obserwacja w Historii śladów)."""
        card = QFrame()
        card.setStyleSheet(
            f"QFrame {{ background-color: {bg_color}; border: 1px solid {border_color}; "
            f"border-radius: 10px; }}"
        )
        c_layout = QVBoxLayout(card)
        c_layout.setContentsMargins(13, 9, 13, 9)
        c_layout.setSpacing(4)
        c_layout.addWidget(self._make_rich_label(html_content))

        if indent > 0:
            row = QWidget()
            row.setStyleSheet("background: transparent; border: none;")
            r_layout = QVBoxLayout(row)
            r_layout.setContentsMargins(indent, 0, 0, 0)
            r_layout.setSpacing(0)
            r_layout.addWidget(card)
            self._layout.insertWidget(self._layout.count() - 1, row)
        else:
            self._layout.insertWidget(self._layout.count() - 1, card)
        self._plain_messages.append(html_content)
        if auto_scroll:
            QTimer.singleShot(0, self._scroll_to_bottom)

    def _make_rich_label(self, html_content: str) -> QLabel:
        lbl = QLabel(html_content)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setWordWrap(True)
        lbl.setOpenExternalLinks(False)
        lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        lbl.setStyleSheet("background: transparent; border: none;")
        lbl.linkHovered.connect(self._on_link_hovered)
        lbl.linkActivated.connect(self._on_link_activated)
        return lbl

    def _on_link_hovered(self, url: str) -> None:
        if url.startswith("source:"):
            src = url.removeprefix("source:").strip()
            QToolTip.showText(QCursor.pos(), f"Źródło: {src}", self)
        else:
            QToolTip.hideText()

    def _on_link_activated(self, url: str) -> None:
        if url.startswith("source:"):
            src = url.removeprefix("source:").strip()
            if src:
                self.source_clicked.emit(src)

    def _current_known_notes(self) -> set[str] | None:
        return self._note_resolver() if self._note_resolver is not None else None

    def _extract_dropped_file(self, event) -> Path | None:
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if is_supported_attachment(path):
                return path
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime is not None and (
            mime.hasFormat(NOTE_MIME_TYPE)
            or self._extract_dropped_file(event) is not None
        ):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        mime = event.mimeData()
        if mime is not None and (
            mime.hasFormat(NOTE_MIME_TYPE)
            or self._extract_dropped_file(event) is not None
        ):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasFormat(NOTE_MIME_TYPE):
            rel_path = (
                bytes(mime.data(NOTE_MIME_TYPE))
                .decode("utf-8", errors="ignore")
                .strip()
            )
            if rel_path:
                self.note_dropped.emit(rel_path)
                event.acceptProposedAction()
                return
        dropped_file = self._extract_dropped_file(event)
        if dropped_file is not None:
            self.file_dropped.emit(dropped_file)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def _scroll_to_bottom(self) -> None:
        sb = self.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())
