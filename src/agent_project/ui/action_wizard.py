"""Dwuetapowy kreator akcji dla baz wiedzy (pliki -> dodatkowe uwagi) oraz dialog usuwania."""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from agent_project.file_extract import is_supported_attachment
from agent_project.ui.autocomplete import extract_clipboard_image_path
from agent_project.ui.helpers import format_size
from agent_project.ui.icon_utils import icon_size, svg_icon, svg_pixmap

SUPPORTED_DIALOG_FILTER = (
    "Obsługiwane pliki (*.txt *.md *.markdown *.docx *.pdf *.csv *.xlsx *.pptx *.png *.jpg *.jpeg *.webp *.bmp);;"
    "Dokumenty (*.txt *.md *.markdown *.docx *.pdf *.csv *.xlsx *.pptx);;"
    "Obrazy (*.png *.jpg *.jpeg *.webp *.bmp)"
)


class EnterSubmitTextEdit(QTextEdit):
    """Pole tekstowe uwag: Enter zatwierdza i uruchamia zadanie, Shift+Enter wstawia nową linię."""

    submitted = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
                return
            self.submitted.emit()
            return
        super().keyPressEvent(event)


class FileDropZone(QFrame):
    """Graficzna strefa przeciągania lub wyboru plików z urządzenia."""

    files_added = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._set_hover_style(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 28, 24, 28)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        upload_ico = QLabel()
        upload_ico.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_ico.setPixmap(svg_pixmap("upload", "#00e65c", 28))
        upload_ico.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(upload_ico)

        title = QLabel("Przeciągnij pliki tutaj lub kliknij, aby wybrać z urządzenia")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 14px; font-weight: 600; color: #e6e8f0;")
        layout.addWidget(title)

        hint = QLabel(
            "Obsługiwane: .txt, .md, .pdf, .docx, .csv, .xlsx, .pptx oraz obrazy (także Ctrl+V)"
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("font-size: 11px; color: #8b92a8;")
        layout.addWidget(hint)

    def _set_hover_style(self, active: bool) -> None:
        border = "#00e65c" if active else "#363e52"
        bg = "#0e2619" if active else "#131720"
        self.setStyleSheet(
            f"FileDropZone {{ background-color: {bg}; border: 1.5px dashed {border}; "
            "border-radius: 10px; }}"
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.pick_files()
        super().mousePressEvent(event)

    def pick_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Wybierz pliki z urządzenia",
            str(Path.home()),
            SUPPORTED_DIALOG_FILTER,
        )
        if paths:
            self.files_added.emit([Path(p) for p in paths])

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(
                is_supported_attachment(Path(u.toLocalFile()))
                for u in urls
                if u.isLocalFile()
            ):
                self._set_hover_style(True)
                event.acceptProposedAction()
                return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_hover_style(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_hover_style(False)
        accepted: list[Path] = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if is_supported_attachment(p):
                accepted.append(p)
        if accepted:
            self.files_added.emit(accepted)
            event.acceptProposedAction()
            return
        event.ignore()


class ActionWizardDialog(QDialog):
    """2-krokowy popup: (1) wybór/przeciągnięcie plików (+ nazwa bazy) -> (2) uwagi + Enter."""

    def __init__(
        self,
        *,
        action_title: str,
        action_description: str,
        target_base: str = "",
        require_base_name: bool = False,
        files_optional: bool = True,
        existing_bases: list[str] | None = None,
        notes_placeholder: str = "Dodatkowe uwagi lub pytanie (opcjonalnie). Enter wykonuje zadanie.",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(action_title)
        self.resize(620, 470)
        self.setMinimumSize(520, 390)

        self.action_title = action_title
        self.target_base = target_base
        self.require_base_name = require_base_name
        self.files_optional = files_optional
        self._existing_bases = {b.lower() for b in (existing_bases or [])}
        self._selected_files: list[Path] = []
        self._notes_placeholder = notes_placeholder

        self.result_base_name: str = target_base
        self.result_files: list[Path] = []
        self.result_notes: str = ""

        self._build_ui(action_description)

    def _build_ui(self, action_description: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        # Nagłówek + wskaźnik kroku
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title_lbl = QLabel(self.action_title)
        title_lbl.setStyleSheet("font-size: 16px; font-weight: 700; color: #f4f5f9;")
        desc_lbl = QLabel(action_description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("font-size: 12px; color: #9aa2ba;")
        title_box.addWidget(title_lbl)
        title_box.addWidget(desc_lbl)
        header.addLayout(title_box, stretch=1)

        self.step_badge = QLabel("Krok 1 z 2")
        self.step_badge.setStyleSheet(
            "color: #5cff9d; background-color: #0d2417; border: 1px solid #00a846; "
            "border-radius: 6px; padding: 4px 10px; font-size: 11px; font-weight: 600;"
        )
        header.addWidget(self.step_badge, alignment=Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_step1_files())
        self.stack.addWidget(self._build_step2_notes())
        root.addWidget(self.stack, stretch=1)

        # Stopka przycisków
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #e08283; font-size: 12px;")
        footer.addWidget(self.error_label, stretch=1)

        self.cancel_btn = QPushButton("Anuluj")
        self.cancel_btn.setProperty("class", "secondary")
        self.cancel_btn.clicked.connect(self.reject)
        footer.addWidget(self.cancel_btn)

        self.back_btn = QPushButton("Wstecz")
        self.back_btn.setIcon(svg_icon("arrow-left", "#dbe0ee", 14))
        self.back_btn.setIconSize(icon_size(14))
        self.back_btn.setProperty("class", "secondary")
        self.back_btn.setVisible(False)
        self.back_btn.clicked.connect(self._go_step1)
        footer.addWidget(self.back_btn)

        self.next_btn = QPushButton("Dalej")
        self.next_btn.setIcon(svg_icon("arrow-right", "#04140a", 14))
        self.next_btn.setIconSize(icon_size(14))
        self.next_btn.setDefault(True)
        self.next_btn.setAutoDefault(True)
        self.next_btn.clicked.connect(self._go_step2)
        footer.addWidget(self.next_btn)

        self.run_btn = QPushButton("Wykonaj")
        self.run_btn.setIcon(svg_icon("check", "#04140a", 14))
        self.run_btn.setIconSize(icon_size(14))
        self.run_btn.setVisible(False)
        self.run_btn.clicked.connect(self._submit_final)
        footer.addWidget(self.run_btn)

        root.addLayout(footer)
        self._update_next_label()

    def _build_step1_files(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        if self.require_base_name:
            name_lbl = QLabel("Nazwa nowej bazy wiedzy (folder):")
            name_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #d4dae8;")
            layout.addWidget(name_lbl)

            self.base_name_input = QLineEdit()
            self.base_name_input.setPlaceholderText("np. Algorytmy_2026 lub Projekt_Semestralny")
            self.base_name_input.returnPressed.connect(self._go_step2)
            layout.addWidget(self.base_name_input)
        else:
            self.base_name_input = None

        self.drop_zone = FileDropZone(self)
        self.drop_zone.files_added.connect(self._add_files)
        layout.addWidget(self.drop_zone)

        list_header = QHBoxLayout()
        self.files_count_label = QLabel("Wybrane pliki: 0")
        self.files_count_label.setStyleSheet("font-size: 12px; color: #9aa2ba;")
        list_header.addWidget(self.files_count_label)
        list_header.addStretch()

        pick_btn = QPushButton("Dodaj z urządzenia...")
        pick_btn.setIcon(svg_icon("plus", "#dbe0ee", 13))
        pick_btn.setIconSize(icon_size(13))
        pick_btn.setProperty("class", "chip")
        pick_btn.clicked.connect(self.drop_zone.pick_files)
        list_header.addWidget(pick_btn)

        self.remove_file_btn = QPushButton("Usuń zaznaczony")
        self.remove_file_btn.setIcon(svg_icon("trash-2", "#fca5a5", 13))
        self.remove_file_btn.setIconSize(icon_size(13))
        self.remove_file_btn.setProperty("class", "chip")
        self.remove_file_btn.setEnabled(False)
        self.remove_file_btn.clicked.connect(self._remove_selected_file)
        list_header.addWidget(self.remove_file_btn)
        layout.addLayout(list_header)

        self.files_list = QListWidget()
        self.files_list.setStyleSheet(
            "QListWidget { background-color: #131720; border: 1px solid #262c3b; "
            "border-radius: 6px; padding: 4px; }"
        )
        self.files_list.itemSelectionChanged.connect(
            lambda: self.remove_file_btn.setEnabled(bool(self.files_list.selectedItems()))
        )
        layout.addWidget(self.files_list, stretch=1)
        return page

    def _build_step2_notes(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(10)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "background-color: #151a24; border: 1px solid #2a3345; border-radius: 8px; "
            "padding: 10px 12px; font-size: 12px; color: #cfd6e6;"
        )
        layout.addWidget(self.summary_label)

        notes_lbl = QLabel("Dodatkowe uwagi / zadanie dla agenta:")
        notes_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #d4dae8;")
        layout.addWidget(notes_lbl)

        self.notes_edit = EnterSubmitTextEdit()
        self.notes_edit.setPlaceholderText(self._notes_placeholder)
        self.notes_edit.setStyleSheet(
            "QTextEdit { background-color: #131720; border: 1px solid #313b50; "
            "border-radius: 8px; padding: 10px; font-size: 13px; color: #eef1f7; }"
        )
        self.notes_edit.submitted.connect(self._submit_final)
        layout.addWidget(self.notes_edit, stretch=1)

        tip = QLabel("Enter: uruchom zadanie od razu   |   Shift+Enter: nowa linia")
        tip.setStyleSheet("font-size: 11px; color: #8b92a8;")
        layout.addWidget(tip)
        return page

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            self.stack.currentIndex() == 0
            and event.matches(QKeySequence.StandardKey.Paste)
        ):
            img = extract_clipboard_image_path()
            if img is not None:
                self._add_files([img])
                return
        super().keyPressEvent(event)

    def _add_files(self, paths: list[Path]) -> None:
        existing_resolved = {p.resolve() for p in self._selected_files}
        for path in paths:
            if not is_supported_attachment(path):
                continue
            rp = path.resolve()
            if rp in existing_resolved:
                continue
            self._selected_files.append(path)
            existing_resolved.add(rp)
            size_txt = format_size(path.stat().st_size) if path.exists() else ""
            item = QListWidgetItem(f"{path.name}   ({size_txt})")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(str(path))
            self.files_list.addItem(item)
        self.files_count_label.setText(f"Wybrane pliki: {len(self._selected_files)}")
        self.error_label.setText("")
        self._update_next_label()

    def _remove_selected_file(self) -> None:
        row = self.files_list.currentRow()
        if row < 0:
            return
        self.files_list.takeItem(row)
        self._selected_files.pop(row)
        self.files_count_label.setText(f"Wybrane pliki: {len(self._selected_files)}")
        self._update_next_label()

    def _update_next_label(self) -> None:
        if self.files_optional and not self._selected_files:
            self.next_btn.setText("Pomiń pliki")
        else:
            self.next_btn.setText("Dalej")

    def _validate_base_name(self) -> str | None:
        if self.base_name_input is None:
            return self.target_base
        raw = self.base_name_input.text().strip()
        if not raw:
            self.error_label.setText("Podaj nazwę nowej bazy wiedzy.")
            return None
        if any(ch in raw for ch in ("/", "\\", "..", ":", "*", "?", '"', "<", ">", "|")):
            self.error_label.setText("Nazwa zawiera niedozwolone znaki.")
            return None
        if raw.lower() in self._existing_bases:
            self.error_label.setText("Baza o takiej nazwie już istnieje.")
            return None
        return raw

    def _go_step2(self) -> None:
        base_name = self._validate_base_name()
        if base_name is None:
            return
        if not self.files_optional and not self._selected_files:
            self.error_label.setText("Wybierz przynajmniej jeden plik.")
            return

        self.result_base_name = base_name
        self.error_label.setText("")
        files_summary = (
            ", ".join(p.name for p in self._selected_files[:4])
            + (
                f" (+{len(self._selected_files) - 4} więcej)"
                if len(self._selected_files) > 4
                else ""
            )
            if self._selected_files
            else "brak (tylko zawartość bazy)"
        )
        self.summary_label.setText(
            f"Baza: {base_name}\nPliki wejściowe: {files_summary}"
        )
        self.step_badge.setText("Krok 2 z 2")
        self.stack.setCurrentIndex(1)
        self.back_btn.setVisible(True)
        self.next_btn.setVisible(False)
        self.next_btn.setDefault(False)
        self.run_btn.setVisible(True)
        self.run_btn.setDefault(True)
        self.notes_edit.setFocus()

    def _go_step1(self) -> None:
        self.error_label.setText("")
        self.step_badge.setText("Krok 1 z 2")
        self.stack.setCurrentIndex(0)
        self.back_btn.setVisible(False)
        self.run_btn.setVisible(False)
        self.run_btn.setDefault(False)
        self.next_btn.setVisible(True)
        self.next_btn.setDefault(True)

    def _submit_final(self) -> None:
        self.result_files = list(self._selected_files)
        self.result_notes = self.notes_edit.toPlainText().strip()
        self.accept()


class DeleteNotesDialog(QDialog):
    """Dialog wyboru notatek do usunięcia z wybranej bazy wiedzy."""

    def __init__(
        self,
        base_name: str,
        note_rel_paths: list[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Usuń informacje - {base_name}")
        self.resize(520, 400)
        self.selected_notes: list[str] = []
        self._checkboxes: list[tuple[str, QCheckBox]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)

        title = QLabel(f"Zaznacz notatki do usunięcia z bazy: {base_name}")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f4f5f9;")
        layout.addWidget(title)

        note_hint = QLabel(
            "Usunięcie wymaga ostatecznego potwierdzenia i zapisuje kopię w historii Undo."
        )
        note_hint.setWordWrap(True)
        note_hint.setStyleSheet("font-size: 12px; color: #9aa2ba;")
        layout.addWidget(note_hint)

        list_widget = QListWidget()
        list_widget.setStyleSheet(
            "QListWidget { background-color: #131720; border: 1px solid #2a3142; "
            "border-radius: 6px; padding: 6px; }"
        )
        for rel in note_rel_paths:
            item = QListWidgetItem()
            cb = QCheckBox(rel)
            cb.setStyleSheet("color: #e6e8f0; padding: 3px;")
            list_widget.addItem(item)
            list_widget.setItemWidget(item, cb)
            item.setSizeHint(cb.sizeHint())
            self._checkboxes.append((rel, cb))
        layout.addWidget(list_widget, stretch=1)

        footer = QHBoxLayout()
        footer.addStretch()
        cancel_btn = QPushButton("Anuluj")
        cancel_btn.setProperty("class", "secondary")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        del_btn = QPushButton("Usuń zaznaczone")
        del_btn.setIcon(svg_icon("trash-2", "#f5c2c7", 14))
        del_btn.setIconSize(icon_size(14))
        del_btn.setStyleSheet(
            "QPushButton { background-color: #4a2328; color: #f5c2c7; "
            "border: 1px solid #7d3840; border-radius: 6px; padding: 7px 14px; font-weight: 600; } "
            "QPushButton:hover { background-color: #5e2c33; }"
        )
        del_btn.clicked.connect(self._confirm)
        footer.addWidget(del_btn)
        layout.addLayout(footer)

    def _confirm(self) -> None:
        self.selected_notes = [
            rel for rel, cb in self._checkboxes if cb.isChecked()
        ]
        if not self.selected_notes:
            return
        self.accept()
