"""Dynamiczne drzewo baz wiedzy (VaultTreePanel) z PPM, podświetlaniem i edytorem notatek."""

from pathlib import Path

from PySide6.QtCore import QMimeData, QSize, Qt, QUrl, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QDrag,
    QFont,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from agent_project.file_extract import (
    SUPPORTED_ATTACHMENT_EXTENSIONS,
    is_image_file,
)
from agent_project.tools import (
    ALLOWED_NOTE_EXTENSIONS,
    create_vault_folder,
    create_vault_note,
    delete_vault_folder,
    delete_vault_note,
)
from agent_project.ui.icon_utils import icon_size, svg_icon


def _file_icon(path: Path, size: int = 13, *, muted: bool = False):
    """Dobiera ikonę SVG dopasowaną do typu pliku."""
    ext = path.suffix.lower()
    if is_image_file(path):
        return svg_icon("eye", "#6ee7b7" if not muted else "#7aa899", size)
    if ext in {".pdf", ".docx"}:
        return svg_icon("book-open", "#7dd3fc" if not muted else "#7a9fb8", size)
    return svg_icon("scroll-text", "#9ea6ba" if not muted else "#94a3b8", size)

ROLE_REL_PATH = Qt.ItemDataRole.UserRole + 1
ROLE_IS_DIR = Qt.ItemDataRole.UserRole + 2
ROLE_ABS_PATH = Qt.ItemDataRole.UserRole + 3
NOTE_MIME_TYPE = "application/x-loomvault-note"


class _DraggableVaultTree(QTreeWidget):
    """Drzewo baz wiedzy umożliwiające przeciąganie plików notatek na czat."""

    def startDrag(self, supportedActions) -> None:
        item = self.currentItem()
        if item is None:
            return
        if bool(item.data(0, ROLE_IS_DIR)):
            return
        rel_path = str(item.data(0, ROLE_REL_PATH) or "").strip()
        if not rel_path or rel_path == "__sep__":
            return
        abs_str = str(item.data(0, ROLE_ABS_PATH) or "").strip()
        abs_path = Path(abs_str) if abs_str else None

        mime = QMimeData()
        if abs_path and abs_path.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
            mime.setUrls([QUrl.fromLocalFile(str(abs_path))])
        else:
            mime.setData(NOTE_MIME_TYPE, rel_path.encode("utf-8"))
            mime.setText(rel_path)

        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


_DEFAULT_FG = QColor("#d7dbe6")
_FOLDER_FG = QColor("#f0f2f7")
_ANALYZING_BG = QColor("#362a11")
_ANALYZING_FG = QColor("#fcd34d")
_FINAL_BG = QColor("#122e24")
_FINAL_FG = QColor("#6ee7b7")


class NoteEditorDialog(QDialog):
    """Prosty, czytelny edytor tekstowy dla notatek .md/.txt (jak Notatnik)."""

    def __init__(
        self,
        file_path: Path,
        display_name: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.file_path = file_path
        self.display_name = display_name
        self._dirty = False
        self.saved = False

        self.setWindowTitle(f"Edytor — {display_name}")
        self.resize(760, 560)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title_lbl = QLabel(display_name)
        title_lbl.setStyleSheet("font-size: 14px; font-weight: 700; color: #f5f5f7;")
        header.addWidget(title_lbl, 1)

        path_lbl = QLabel(str(file_path))
        path_lbl.setStyleSheet("font-size: 11px; color: #8b90a0;")
        header.addWidget(path_lbl)
        root.addLayout(header)

        self.editor = QPlainTextEdit()
        self.editor.setStyleSheet(
            """
            QPlainTextEdit {
                background-color: #141518;
                border: 1px solid #2d313d;
                border-radius: 8px;
                padding: 10px;
                color: #eef0f6;
                font-family: 'Cascadia Code', 'Consolas', 'Courier New', monospace;
                font-size: 13px;
            }
            """
        )
        try:
            content = file_path.read_text(encoding="utf-8")
        except OSError:
            content = ""
        self.editor.setPlainText(content)
        self.editor.textChanged.connect(self._mark_dirty)
        root.addWidget(self.editor, 1)

        footer = QHBoxLayout()
        self.status_lbl = QLabel("Zapisano (UTF-8)  •  Ctrl+S zapisuje zmiany")
        self.status_lbl.setStyleSheet("font-size: 11px; color: #8b90a0;")
        footer.addWidget(self.status_lbl, 1)

        cancel_btn = QPushButton("Anuluj")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self.save_btn = QPushButton("Zapisz")
        self.save_btn.setObjectName("PrimaryButton")
        self.save_btn.setIcon(svg_icon("circle-check", "#ffffff", 14))
        self.save_btn.setIconSize(icon_size(14))
        self.save_btn.clicked.connect(self.save_file)
        footer.addWidget(self.save_btn)
        root.addLayout(footer)

        shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        shortcut.activated.connect(self.save_file)

    def _mark_dirty(self) -> None:
        if not self._dirty:
            self._dirty = True
            self.setWindowTitle(f"Edytor — {self.display_name} *")
            self.status_lbl.setText("Niezapisane zmiany  •  Ctrl+S aby zapisać")
            self.status_lbl.setStyleSheet("font-size: 11px; color: #fcd34d;")

    def save_file(self) -> None:
        try:
            self.file_path.write_text(self.editor.toPlainText(), encoding="utf-8")
        except OSError as err:
            QMessageBox.warning(
                self,
                "Błąd zapisu",
                f"Nie udało się zapisać pliku:\n{err}",
            )
            return
        self._dirty = False
        self.saved = True
        self.setWindowTitle(f"Edytor — {self.display_name}")
        self.status_lbl.setText("Zapisano pomyślnie")
        self.status_lbl.setStyleSheet("font-size: 11px; color: #6ee7b7;")

    def reject(self) -> None:
        if self._dirty:
            choice = QMessageBox.question(
                self,
                "Niezapisane zmiany",
                f"Plik '{self.display_name}' ma niezapisane zmiany. Zamknąć bez zapisu?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return
        super().reject()


class VaultTreePanel(QWidget):
    """Lewa kolumna UI: dynamiczne drzewo baz wiedzy (bez węzła 'vaults')."""

    vault_changed = Signal()
    note_opened = Signal(str)
    add_notes_requested = Signal(str)

    def __init__(
        self,
        vaults_root: Path,
        inbox_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vaults_root = vaults_root.resolve()
        self._inbox_dir = inbox_dir.resolve() if inbox_dir else None
        self._analyzing_paths: set[str] = set()
        self._final_paths: set[str] = set()

        self.setObjectName("Card")
        self.setMinimumWidth(235)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 20, 14)
        layout.setSpacing(10)

        # Nagłówek panelu baz wiedzy
        header = QHBoxLayout()
        header.setSpacing(6)
        icon_lbl = QLabel()
        icon_lbl.setPixmap(svg_icon("book-open", "#a78bfa", 16).pixmap(16, 16))
        header.addWidget(icon_lbl)

        title = QLabel("Bazy wiedzy")
        title.setStyleSheet("font-size: 13px; font-weight: 700; color: #f5f5f7;")
        header.addWidget(title, 1)

        refresh_btn = QPushButton()
        refresh_btn.setToolTip("Odśwież bazy wiedzy")
        refresh_btn.setIcon(svg_icon("refresh-cw", "#c5cad8", 13))
        refresh_btn.setIconSize(icon_size(13))
        refresh_btn.setFixedSize(26, 26)
        refresh_btn.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid #2b2f3c; border-radius: 6px; padding: 0; }"
            "QPushButton:hover { background: #262936; }"
        )
        refresh_btn.clicked.connect(self.refresh)
        header.addWidget(refresh_btn)

        new_base_btn = QPushButton()
        new_base_btn.setToolTip("Nowa baza wiedzy (folder)")
        new_base_btn.setIcon(svg_icon("folder", "#c5cad8", 13))
        new_base_btn.setIconSize(icon_size(13))
        new_base_btn.setFixedSize(26, 26)
        new_base_btn.setStyleSheet(
            "QPushButton { background: transparent; border: 1px solid #2b2f3c; border-radius: 6px; padding: 0; }"
            "QPushButton:hover { background: #262936; }"
        )
        new_base_btn.clicked.connect(lambda: self._prompt_create_folder(""))
        header.addWidget(new_base_btn)
        layout.addLayout(header)

        # Wskaźnik aktywnej ścieżki baz (skrócony)
        self.root_hint = QLabel()
        self.root_hint.setStyleSheet("font-size: 10px; color: #7e8494;")
        self.root_hint.setWordWrap(True)
        layout.addWidget(self.root_hint)

        # Główne drzewo baz (bez węzła-opakowania "vaults")
        self.tree = _DraggableVaultTree()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(16)
        self.tree.setAnimated(True)
        self.tree.setExpandsOnDoubleClick(False)
        self.tree.setDragEnabled(True)
        self.tree.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._open_context_menu)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.setStyleSheet(
            """
            QTreeWidget {
                background-color: #141518;
                border: 1px solid #282a31;
                border-radius: 8px;
                padding: 4px;
                font-size: 12px;
                outline: none;
            }
            QTreeWidget::item {
                padding: 5px 6px;
                border-radius: 5px;
            }
            QTreeWidget::item:hover {
                background-color: #20232c;
            }
            QTreeWidget::item:selected {
                background-color: #2b2740;
                color: #f5f5f7;
            }
            """
        )
        layout.addWidget(self.tree, 1)

        self.refresh()

    @property
    def vaults_root(self) -> Path:
        return self._vaults_root

    def set_vaults_root(self, new_root: Path) -> None:
        self._vaults_root = new_root.resolve()
        self._analyzing_paths.clear()
        self._final_paths.clear()
        self.refresh()

    def set_active_paths(
        self,
        analyzing: set[str] | None = None,
        final_sources: set[str] | None = None,
    ) -> None:
        """Dynamicznie podświetla analizowane bazy/pliki (bursztyn) i źródła końcowe (szmaragd)."""
        self._analyzing_paths = {
            p.replace("\\", "/").strip() for p in (analyzing or set()) if p
        }
        self._final_paths = {
            p.replace("\\", "/").strip() for p in (final_sources or set()) if p
        }
        self._apply_highlights()

    def clear_highlights(self) -> None:
        self._analyzing_paths.clear()
        self._final_paths.clear()
        self._apply_highlights()

    def refresh(self) -> None:
        """Przebudowuje drzewo bezpośrednio z zawartości vaults_root (bez węzła 'vaults')."""
        self.tree.clear()
        self._vaults_root.mkdir(parents=True, exist_ok=True)
        self.root_hint.setText(str(self._vaults_root))
        self.root_hint.setToolTip(f"Folder baz wiedzy (Obsidian): {self._vaults_root}")

        # Sekcja Inbox (surowe notatki) NA GÓRZE, oddzielona linią od baz wiedzy
        if self._inbox_dir and self._inbox_dir.exists():
            inbox_files = sorted(
                (
                    f
                    for f in self._inbox_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS
                ),
                key=lambda p: p.name.lower(),
            )
            if inbox_files:
                inbox_item = QTreeWidgetItem(self.tree, ["Inbox (surowe)"])
                inbox_item.setIcon(0, svg_icon("download", "#94a3b8", 14))
                inbox_item.setData(0, ROLE_REL_PATH, "")
                inbox_item.setData(0, ROLE_IS_DIR, True)
                inbox_item.setData(0, ROLE_ABS_PATH, str(self._inbox_dir))
                font = inbox_item.font(0)
                font.setBold(True)
                inbox_item.setFont(0, font)
                inbox_item.setForeground(0, QBrush(QColor("#94a3b8")))
                for f in inbox_files:
                    child = QTreeWidgetItem(inbox_item, [f.name])
                    child.setIcon(0, _file_icon(f, 13, muted=True))
                    child.setData(0, ROLE_REL_PATH, f"inbox/{f.name}")
                    child.setData(0, ROLE_IS_DIR, False)
                    child.setData(0, ROLE_ABS_PATH, str(f))
                    child.setForeground(0, QBrush(QColor("#b8bfd0")))
                    tip = (
                        f"inbox/{f.name}  (2× klik aby edytować)"
                        if f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS
                        else f"inbox/{f.name}  (2× klik aby otworzyć)"
                    )
                    child.setToolTip(0, tip)
                inbox_item.setExpanded(True)

                # Pozioma linia oddzielająca Inbox od właściwych baz wiedzy
                sep_item = QTreeWidgetItem(self.tree)
                sep_item.setFlags(Qt.ItemFlag.NoItemFlags)
                sep_item.setData(0, ROLE_REL_PATH, "__sep__")
                sep_item.setData(0, ROLE_IS_DIR, False)
                sep_item.setSizeHint(0, QSize(0, 12))
                sep_holder = QWidget()
                sep_holder.setStyleSheet("background: transparent;")
                sep_layout = QVBoxLayout(sep_holder)
                sep_layout.setContentsMargins(6, 5, 6, 5)
                sep_line = QFrame()
                sep_line.setFrameShape(QFrame.Shape.HLine)
                sep_line.setStyleSheet(
                    "background-color: #2f3548; border: none; max-height: 1px; min-height: 1px;"
                )
                sep_layout.addWidget(sep_line)
                self.tree.setItemWidget(sep_item, 0, sep_holder)

        self._populate_dir(self.tree.invisibleRootItem(), self._vaults_root)
        self._apply_highlights()

    def _populate_dir(
        self, parent_item: QTreeWidgetItem, directory: Path
    ) -> tuple[int, int]:
        """Rekurencyjnie wypełnia węzły drzewa (foldery baz wiedzy + pliki .md/.txt)."""
        entries = sorted(
            (e for e in directory.iterdir() if not e.name.startswith(".")),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        folder_count = 0
        file_count = 0

        for entry in entries:
            rel = entry.relative_to(self._vaults_root).as_posix()
            if entry.is_dir():
                folder_count += 1
                item = QTreeWidgetItem(parent_item, [entry.name])
                item.setIcon(0, svg_icon("folder", "#a78bfa", 14))
                item.setData(0, ROLE_REL_PATH, rel)
                item.setData(0, ROLE_IS_DIR, True)
                item.setData(0, ROLE_ABS_PATH, str(entry))
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
                item.setForeground(0, QBrush(_FOLDER_FG))
                _sub_f, sub_n = self._populate_dir(item, entry)
                file_count += sub_n
                item.setExpanded(True)
                item.setToolTip(0, f"Baza wiedzy: {rel} ({sub_n} plików)")
            elif entry.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS:
                file_count += 1
                item = QTreeWidgetItem(parent_item, [entry.name])
                item.setIcon(0, _file_icon(entry, 13))
                item.setData(0, ROLE_REL_PATH, rel)
                item.setData(0, ROLE_IS_DIR, False)
                item.setData(0, ROLE_ABS_PATH, str(entry))
                item.setForeground(0, QBrush(_DEFAULT_FG))
                tip = (
                    f"{rel}  (2× klik aby edytować)"
                    if entry.suffix.lower() in ALLOWED_NOTE_EXTENSIONS
                    else f"{rel}  (2× klik aby otworzyć)"
                )
                item.setToolTip(0, tip)

        return folder_count, file_count

    def _matches_set(self, rel_path: str, name: str, path_set: set[str]) -> bool:
        if not path_set or not rel_path:
            return False
        rel_low = rel_path.lower()
        name_low = name.lower()
        for target in path_set:
            t_low = target.lower().strip("/")
            if t_low == rel_low or t_low == name_low:
                return True
            if Path(t_low).name == name_low and name_low.endswith(
                (".md", ".markdown", ".txt")
            ):
                return True
        return False

    def _apply_highlights(self) -> None:
        """Podświetla pliki oraz ich nadrzędne foldery baz wiedzy."""
        for idx in range(self.tree.topLevelItemCount()):
            top_item = self.tree.topLevelItem(idx)
            if top_item is not None:
                self._style_item_recursive(top_item)

    def _style_item_recursive(self, item: QTreeWidgetItem) -> tuple[bool, bool]:
        rel = str(item.data(0, ROLE_REL_PATH) or "")
        is_dir = bool(item.data(0, ROLE_IS_DIR))
        name = item.text(0)

        # Inbox i linia separatora nie są podświetlane przez RAG/Vault
        if rel == "__sep__" or (is_dir and not rel):
            return False, False

        is_final = False
        is_analyzing = False
        if not is_dir:
            is_final = self._matches_set(rel, name, self._final_paths)
            is_analyzing = self._matches_set(rel, name, self._analyzing_paths)
        else:
            for c_idx in range(item.childCount()):
                child = item.child(c_idx)
                if child is None:
                    continue
                c_anal, c_fin = self._style_item_recursive(child)
                is_analyzing = is_analyzing or c_anal
                is_final = is_final or c_fin

        font = QFont(item.font(0))
        if is_final:
            item.setBackground(0, QBrush(_FINAL_BG))
            item.setForeground(0, QBrush(_FINAL_FG))
            font.setBold(True)
            item.setIcon(
                0,
                svg_icon(
                    "folder" if is_dir else "circle-check",
                    "#6ee7b7",
                    14 if is_dir else 13,
                ),
            )
            if is_dir:
                item.setExpanded(True)
        elif is_analyzing:
            item.setBackground(0, QBrush(_ANALYZING_BG))
            item.setForeground(0, QBrush(_ANALYZING_FG))
            font.setBold(is_dir)
            item.setIcon(
                0,
                svg_icon(
                    "folder" if is_dir else "loader", "#fcd34d", 14 if is_dir else 13
                ),
            )
            if is_dir:
                item.setExpanded(True)
        else:
            item.setBackground(0, QBrush(Qt.BrushStyle.NoBrush))
            item.setForeground(0, QBrush(_FOLDER_FG if is_dir else _DEFAULT_FG))
            font.setBold(is_dir)
            item.setIcon(
                0,
                svg_icon("folder", "#a78bfa", 14)
                if is_dir
                else _file_icon(Path(name), 13),
            )
        item.setFont(0, font)
        return is_analyzing, is_final

    def _on_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        if bool(item.data(0, ROLE_IS_DIR)):
            item.setExpanded(not item.isExpanded())

    def _on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        is_dir = bool(item.data(0, ROLE_IS_DIR))
        if is_dir:
            return
        abs_str = str(item.data(0, ROLE_ABS_PATH) or "")
        if not abs_str:
            return
        file_path = Path(abs_str)
        if not file_path.exists():
            return
        display = str(item.data(0, ROLE_REL_PATH) or file_path.name)
        if file_path.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(file_path)))
            return
        dlg = NoteEditorDialog(file_path=file_path, display_name=display, parent=self)
        dlg.exec()
        if dlg.saved:
            self.vault_changed.emit()
            self.note_opened.emit(display)

    def _open_context_menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #191c24;
                border: 1px solid #353a4a;
                border-radius: 6px;
                padding: 4px;
                color: #e6e8f0;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #312659;
                color: #ffffff;
            }
            QMenu::item:default {
                font-weight: 700;
                color: #6ee7b7;
            }
            """
        )

        target_rel_dir = ""
        is_dir = True
        is_inbox_root = False
        if item is not None:
            rel = str(item.data(0, ROLE_REL_PATH) or "")
            if rel == "__sep__":
                item = None
            else:
                is_dir = bool(item.data(0, ROLE_IS_DIR))
                is_inbox_root = is_dir and not rel
                if not is_inbox_root:
                    target_rel_dir = rel if is_dir else str(Path(rel).parent.as_posix())
                    if target_rel_dir == ".":
                        target_rel_dir = ""

        # Pierwsza, wyróżniona opcja dla bazy wiedzy (folderu): "Dodaj notatki..."
        if item is not None and is_dir and not is_inbox_root and target_rel_dir:
            act_add_notes = menu.addAction(
                svg_icon("sparkles", "#6ee7b7", 14),
                "Dodaj notatki...",
            )
            act_add_notes.triggered.connect(
                lambda: self.add_notes_requested.emit(target_rel_dir)
            )
            menu.setDefaultAction(act_add_notes)
            menu.addSeparator()

        if item is not None and not is_dir:
            act_edit = menu.addAction(
                svg_icon("scroll-text", "#e6e8f0", 14), "Otwórz / Edytuj"
            )
            act_edit.triggered.connect(lambda: self._on_item_double_clicked(item, 0))
            menu.addSeparator()

        if not is_inbox_root:
            act_new_folder = menu.addAction(
                svg_icon("folder", "#a78bfa", 14),
                "Nowa baza (folder)...",
            )
            act_new_folder.triggered.connect(
                lambda: self._prompt_create_folder(target_rel_dir)
            )

            act_new_note = menu.addAction(
                svg_icon("sparkles", "#6ee7b7", 14),
                "Nowa notatka (.md)...",
            )
            act_new_note.triggered.connect(
                lambda: self._prompt_create_note(target_rel_dir)
            )

        if item is not None and not is_inbox_root:
            rel = str(item.data(0, ROLE_REL_PATH) or "")
            if rel and not rel.startswith("inbox/"):
                menu.addSeparator()
                act_delete = menu.addAction(
                    svg_icon("trash-2", "#f87171", 14),
                    "Usuń folder..." if is_dir else "Usuń notatkę...",
                )
                act_delete.triggered.connect(
                    lambda: self._prompt_delete(rel, is_dir=is_dir)
                )

        menu.addSeparator()
        act_clear_hl = menu.addAction(
            svg_icon("x-circle", "#9ca3b8", 14),
            "Wyczyść podświetlenia",
        )
        act_clear_hl.triggered.connect(self.clear_highlights)

        act_refresh = menu.addAction(
            svg_icon("refresh-cw", "#9ca3b8", 14),
            "Odśwież",
        )
        act_refresh.triggered.connect(self.refresh)

        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _prompt_create_folder(self, parent_rel: str) -> None:
        label = (
            f"Nazwa nowego podfolderu w '{parent_rel}':"
            if parent_rel
            else "Nazwa nowej bazy wiedzy (folderu):"
        )
        name, ok = QInputDialog.getText(self, "Nowa baza (folder)", label)
        if not ok or not name.strip():
            return
        clean = name.strip().strip("/\\")
        target = f"{parent_rel}/{clean}" if parent_rel else clean
        res = create_vault_folder(target, vault_dir=self._vaults_root)
        if res.status != "ok":
            QMessageBox.warning(self, "Nie można utworzyć folderu", res.message)
            return
        self.refresh()
        self.vault_changed.emit()

    def _prompt_create_note(self, parent_rel: str) -> None:
        label = (
            f"Nazwa pliku (.md) w '{parent_rel}':"
            if parent_rel
            else "Nazwa nowego pliku notatki (.md):"
        )
        name, ok = QInputDialog.getText(self, "Nowa notatka", label)
        if not ok or not name.strip():
            return
        clean = name.strip().strip("/\\")
        if not Path(clean).suffix:
            clean += ".md"
        target = f"{parent_rel}/{clean}" if parent_rel else clean
        title = Path(clean).stem.replace("_", " ")
        res = create_vault_note(
            target,
            content=f"# {title}\n\n",
            vault_dir=self._vaults_root,
        )
        if res.status != "ok":
            QMessageBox.warning(self, "Nie można utworzyć notatki", res.message)
            return
        self.refresh()
        self.vault_changed.emit()
        created_path = self._vaults_root / res.data["filename"]
        if created_path.exists():
            dlg = NoteEditorDialog(
                file_path=created_path,
                display_name=res.data["filename"],
                parent=self,
            )
            dlg.exec()
            if dlg.saved:
                self.vault_changed.emit()

    def _prompt_delete(self, rel_path: str, *, is_dir: bool) -> None:
        kind = "folder bazy wiedzy wraz z zawartością" if is_dir else "notatkę"
        choice = QMessageBox.question(
            self,
            "Potwierdź usunięcie",
            f"Czy na pewno usunąć {kind}:\n'{rel_path}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if choice != QMessageBox.StandardButton.Yes:
            return

        if is_dir:
            res = delete_vault_folder(rel_path, vault_dir=self._vaults_root)
        else:
            res = delete_vault_note(rel_path, vault_dir=self._vaults_root)

        if res.status != "ok":
            QMessageBox.warning(self, "Nie można usunąć", res.message)
            return
        self.refresh()
        self.vault_changed.emit()
