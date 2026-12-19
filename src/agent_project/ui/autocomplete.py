"""Autouzupełnianie w stylu Notepad++ oraz wklejanie obrazów ze schowka (Ctrl+V)."""

import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QEvent, QStringListModel, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QKeyEvent,
    QKeySequence,
    QSyntaxHighlighter,
    QTextCharFormat,
)
from PySide6.QtWidgets import QApplication, QCompleter, QTextEdit

from agent_project.file_extract import (
    SUPPORTED_ATTACHMENT_EXTENSIONS,
    is_supported_attachment,
)

_WORD_DELIMITERS = set(" \t\r\n,;()[]{}\"'?!:<>")
_EXCLUDED_DATA_DIRS = {"eval", "images"}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
NOTE_MIME_TYPE = "application/x-loomvault-note"
DEFAULT_CLIPBOARD_DIR = Path(".cache/clipboard")


def save_clipboard_image(
    image: QImage,
    target_dir: Path | None = None,
) -> Path:
    """Zapisuje obraz ze schowka jako PNG w lokalnym katalogu cache (ignorowanym w Git)."""
    out_dir = (target_dir or DEFAULT_CLIPBOARD_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = out_dir / f"paste_{stamp}.png"
    image.save(str(target), "PNG")
    return target


def extract_clipboard_image_path(target_dir: Path | None = None) -> Path | None:
    """Sprawdza schowek systemowy pod kątem grafiki lub skopiowanego pliku obrazu.

    Zwraca ścieżkę do pliku obrazu (PNG w cache dla zrzutów ekranu lub oryginalną
    ścieżkę dla skopiowanego pliku z Eksploratora) albo None, jeśli w schowku jest tylko tekst.
    """
    clipboard = QApplication.clipboard()
    if clipboard is None:
        return None
    mime = clipboard.mimeData()
    if mime is None:
        return None

    # 1. Zrzut ekranu / skopiowany obraz (np. Win+Shift+S, przeglądarka)
    if mime.hasImage():
        img = clipboard.image()
        if not img.isNull():
            return save_clipboard_image(img, target_dir=target_dir)

    # 2. Skopiowany plik graficzny z systemu (np. Ctrl+C w Eksploratorze Windows)
    if mime.hasUrls():
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
                return path

    return None


def collect_vault_suggestions(
    data_dir: Path,
    vaults_root: Path | None = None,
) -> list[str]:
    """Zbiera nazwy baz wiedzy i względne ścieżki notatek (Obsidian/data/vaults)."""
    suggestions: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        if item and item not in seen:
            seen.add(item)
            suggestions.append(item)

    active_vaults = (vaults_root or (data_dir / "vaults")).resolve()
    if active_vaults.exists():
        # Bazy wiedzy (foldery w vaults_root)
        for folder in sorted(
            (d for d in active_vaults.rglob("*") if d.is_dir()),
            key=lambda p: p.relative_to(active_vaults).as_posix().lower(),
        ):
            rel_parts = folder.relative_to(active_vaults).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            rel_dir = folder.relative_to(active_vaults).as_posix()
            _add(folder.name)
            _add(f"{rel_dir}/")

        # Pliki notatek wewnątrz baz wiedzy
        for f in sorted(
            (f for f in active_vaults.rglob("*") if f.is_file()),
            key=lambda p: p.relative_to(active_vaults).as_posix().lower(),
        ):
            rel_parts = f.relative_to(active_vaults).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            rel_file = f.relative_to(active_vaults).as_posix()
            _add(rel_file)
            _add(f.name)

    if data_dir.exists():
        subdirs = sorted(
            (
                d
                for d in data_dir.iterdir()
                if d.is_dir()
                and not d.name.startswith(".")
                and d.name.lower() not in _EXCLUDED_DATA_DIRS
            ),
            key=lambda p: p.name.lower(),
        )
        for folder in subdirs:
            _add(folder.name)
            _add(f"data/{folder.name}/")
            for f in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
                if f.is_file() and not f.name.startswith("."):
                    _add(f"{folder.name}/{f.name}")
                    _add(f.name)

    return suggestions or ["vaults", "inbox"]


def current_word_bounds(text: str, cursor_pos: int) -> tuple[int, int]:
    """Zwraca indeksy (start, end) słowa aktualnie edytowanego pod kursorem."""
    pos = max(0, min(cursor_pos, len(text)))
    start = pos
    while start > 0 and text[start - 1] not in _WORD_DELIMITERS:
        start -= 1
    end = pos
    while end < len(text) and text[end] not in _WORD_DELIMITERS:
        end += 1
    return start, end


def collect_known_refs(
    data_dir: Path,
    vaults_root: Path | None = None,
) -> tuple[set[str], set[str]]:
    """Zwraca (folder_refs, file_refs) — nazwy i ścieżki istniejących baz i plików (lowercase)."""
    folder_refs: set[str] = set()
    file_refs: set[str] = set()

    active_vaults = (vaults_root or (data_dir / "vaults")).resolve()
    if active_vaults.exists():
        for d in active_vaults.rglob("*"):
            if not d.is_dir():
                continue
            rel = d.relative_to(active_vaults)
            if any(part.startswith(".") for part in rel.parts):
                continue
            folder_refs.add(d.name.lower())
            rel_posix = rel.as_posix().lower()
            folder_refs.add(rel_posix)
            folder_refs.add(f"{rel_posix}/")
        for f in active_vaults.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in SUPPORTED_ATTACHMENT_EXTENSIONS:
                continue
            rel = f.relative_to(active_vaults)
            if any(part.startswith(".") for part in rel.parts):
                continue
            file_refs.add(rel.as_posix().lower())
            file_refs.add(f.name.lower())

    inbox_dir = (data_dir / "inbox").resolve()
    if inbox_dir.exists():
        for f in inbox_dir.iterdir():
            if f.is_file() and f.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS:
                file_refs.add(f"inbox/{f.name}".lower())
                file_refs.add(f.name.lower())

    return folder_refs, file_refs


class VaultRefHighlighter(QSyntaxHighlighter):
    """Dynamicznie pogrubia i koloruje istniejące nazwy baz (folderów) i plików podczas pisania."""

    def __init__(self, document) -> None:
        super().__init__(document)
        self._folder_refs: set[str] = set()
        self._file_refs: set[str] = set()

        self._folder_fmt = QTextCharFormat()
        self._folder_fmt.setForeground(QColor("#c4b5fd"))
        self._folder_fmt.setFontWeight(QFont.Weight.Bold)

        self._file_fmt = QTextCharFormat()
        self._file_fmt.setForeground(QColor("#5eb5ff"))
        self._file_fmt.setFontWeight(QFont.Weight.Bold)

    def set_refs(self, folder_refs: set[str], file_refs: set[str]) -> bool:
        if folder_refs == self._folder_refs and file_refs == self._file_refs:
            return False
        self._folder_refs = folder_refs
        self._file_refs = file_refs
        self.rehighlight()
        return True

    def highlightBlock(self, text: str) -> None:
        if not text or (not self._folder_refs and not self._file_refs):
            return
        n = len(text)
        i = 0
        while i < n:
            if text[i] in _WORD_DELIMITERS:
                i += 1
                continue
            start = i
            while i < n and text[i] not in _WORD_DELIMITERS:
                i += 1
            raw_tok = text[start:i]
            norm = raw_tok.replace("\\", "/").lower()
            norm_no_slash = norm.rstrip("/")
            if norm in self._file_refs:
                self.setFormat(start, i - start, self._file_fmt)
            elif norm in self._folder_refs or (
                norm_no_slash and norm_no_slash in self._folder_refs
            ):
                self.setFormat(start, i - start, self._folder_fmt)


class VaultAutoLineEdit(QTextEdit):
    """Jednoliniowe pole tekstowe z podpowiedziami, kolorowaniem baz/plików na żywo i Ctrl+V."""

    returnPressed = Signal()
    image_pasted = Signal(object)
    note_dropped = Signal(str)
    file_dropped = Signal(object)

    def __init__(
        self,
        data_dir: Path,
        vaults_root: Path | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._data_dir = data_dir
        self._vaults_root = vaults_root
        self._last_word_len = 0
        self._last_prefix = ""
        self._last_refresh_ts = 0.0
        self._cached_items: list[str] = []
        self._suppress_text_hook = False

        self.setAcceptRichText(False)
        self.setTabChangesFocus(False)
        self.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFixedHeight(40)
        self.document().setDocumentMargin(0)
        self.setStyleSheet(
            """
            QTextEdit {
                background-color: #12151d;
                border: 1px solid #2e3449;
                border-radius: 7px;
                color: #f4f5f9;
                padding: 8px 10px;
                font-size: 13px;
            }
            QTextEdit:focus {
                border: 1px solid #7c5cff;
            }
            """
        )

        self._highlighter = VaultRefHighlighter(self.document())
        self._model = QStringListModel([], self)
        self._completer = QCompleter(self._model, self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.setWidget(self)
        self._completer.activated.connect(self._insert_completion)

        popup = self._completer.popup()
        popup.setStyleSheet(
            """
            QListView {
                background-color: #191d28;
                border: 1px solid #5c46a6;
                border-radius: 6px;
                color: #e6e8f0;
                padding: 4px;
                font-size: 13px;
            }
            QListView::item {
                padding: 5px 8px;
                border-radius: 4px;
            }
            QListView::item:selected {
                background-color: #3c2c73;
                color: #ffffff;
            }
            """
        )

        self.refresh_suggestions()
        self.setAcceptDrops(True)
        self.textChanged.connect(self._on_text_changed_internal)

    # --- Kompatybilne API z QLineEdit ---
    def text(self) -> str:
        return self.toPlainText()

    def setText(self, text: str) -> None:
        self._suppress_text_hook = True
        try:
            clean = (text or "").replace("\r\n", " ").replace("\n", " ")
            self.setPlainText(clean)
        finally:
            self._suppress_text_hook = False

    def cursorPosition(self) -> int:
        return self.textCursor().position()

    def setCursorPosition(self, pos: int) -> None:
        cursor = self.textCursor()
        clamped = max(0, min(pos, len(self.toPlainText())))
        cursor.setPosition(clamped)
        self.setTextCursor(cursor)

    def insertFromMimeData(self, source) -> None:
        image_path = extract_clipboard_image_path()
        if image_path is not None:
            self.image_pasted.emit(image_path)
            return
        if source is not None and source.hasText():
            flat = source.text().replace("\r\n", " ").replace("\n", " ")
            self.textCursor().insertText(flat)

    def _on_text_changed_internal(self) -> None:
        if self._suppress_text_hook:
            return
        self._on_text_edited(self.toPlainText())

    def insert_note_reference(self, rel_path: str) -> None:
        """Wstawia referencję do notatki w miejscu kursora z poprawnymi odstępami."""
        cleaned = (rel_path or "").strip()
        if not cleaned:
            return
        text = self.text()
        pos = self.cursorPosition()
        before = text[:pos]
        after = text[pos:]
        lead = " " if before and not before[-1].isspace() else ""
        trail = " " if not after or not after[0].isspace() else ""
        updated = f"{before}{lead}{cleaned}{trail}{after}"
        self.setText(updated)
        self.setCursorPosition(len(before) + len(lead) + len(cleaned) + len(trail))
        self.setFocus()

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
            or mime.hasText()
        ):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        mime = event.mimeData()
        if mime is not None and (
            mime.hasFormat(NOTE_MIME_TYPE)
            or self._extract_dropped_file(event) is not None
            or mime.hasText()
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
                self.insert_note_reference(rel_path)
                self.note_dropped.emit(rel_path)
                event.acceptProposedAction()
                return
        dropped_file = self._extract_dropped_file(event)
        if dropped_file is not None:
            self.file_dropped.emit(dropped_file)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def set_vaults_root(self, vaults_root: Path) -> None:
        self._vaults_root = vaults_root
        self.refresh_suggestions(force=True)

    def refresh_suggestions(self, force: bool = True) -> None:
        now = time.monotonic()
        if not force and (now - self._last_refresh_ts) < 4.0 and self._cached_items:
            return
        self._last_refresh_ts = now

        items = collect_vault_suggestions(
            self._data_dir,
            vaults_root=self._vaults_root,
        )
        if items != self._cached_items:
            self._cached_items = items
            self._model.setStringList(items)

        folder_refs, file_refs = collect_known_refs(
            self._data_dir,
            vaults_root=self._vaults_root,
        )
        self._suppress_text_hook = True
        try:
            self._highlighter.set_refs(folder_refs, file_refs)
        finally:
            self._suppress_text_hook = False

    def focusInEvent(self, event) -> None:
        self.refresh_suggestions(force=False)
        super().focusInEvent(event)

    def _on_text_edited(self, text: str) -> None:
        pos = self.cursorPosition()
        start, _ = current_word_bounds(text, pos)
        prefix = text[start:pos]
        if len(prefix) < 2:
            self._last_word_len = len(prefix)
            self._last_prefix = ""
            if self._completer.popup().isVisible():
                self._completer.popup().hide()
            return

        self._last_word_len = len(prefix)
        popup = self._completer.popup()
        if prefix == self._last_prefix and popup.isVisible():
            return
        self._last_prefix = prefix

        self._completer.setCompletionPrefix(prefix)
        if self._completer.completionCount() == 0:
            if popup.isVisible():
                popup.hide()
            return

        first_idx = self._completer.completionModel().index(0, 0)
        popup.setCurrentIndex(first_idx)

        rect = self.cursorRect()
        rect.setWidth(360)
        self._completer.complete(rect)

    def _insert_completion(self, completion: str) -> None:
        text = self.text()
        start, end = current_word_bounds(text, self.cursorPosition())
        updated = text[:start] + completion + text[end:]
        self.setText(updated)
        self.setCursorPosition(start + len(completion))
        self._completer.popup().hide()

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and self._completer.popup().isVisible()
            and event.key() == Qt.Key.Key_Tab
        ):
            self._accept_current_completion()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Paste):
            image_path = extract_clipboard_image_path()
            if image_path is not None:
                self.image_pasted.emit(image_path)
                return
        popup = self._completer.popup()
        if popup.isVisible():
            if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
                self._accept_current_completion()
                return  # Zatwierdza podpowiedź bez wysyłania promptu
            if event.key() == Qt.Key.Key_Escape:
                popup.hide()
                return
            if event.key() in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                QApplication.sendEvent(popup, event)
                return
        if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            self.returnPressed.emit()
            return
        super().keyPressEvent(event)

    def _accept_current_completion(self) -> None:
        popup = self._completer.popup()
        current_idx = popup.currentIndex()
        if current_idx.isValid():
            text = current_idx.data()
            if text:
                self._insert_completion(str(text))
                return
        current = self._completer.currentCompletion()
        if current:
            self._insert_completion(current)
