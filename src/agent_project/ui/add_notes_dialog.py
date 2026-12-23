"""Okno dialogowe 'Dodaj notatki' (z Inbox lub z urządzenia) dla wybranej bazy wiedzy."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from agent_project.file_extract import (
    SUPPORTED_ATTACHMENT_EXTENSIONS,
    is_image_file,
)
from agent_project.ui.icon_utils import icon_size, svg_icon


def _format_size(num_bytes: int) -> str:
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _file_icon(path: Path, size: int = 14):
    ext = path.suffix.lower()
    if is_image_file(path):
        return svg_icon("eye", "#6ee7b7", size)
    if ext in {".pdf", ".docx"}:
        return svg_icon("book-open", "#7dd3fc", size)
    return svg_icon("scroll-text", "#9ea6ba", size)


class AddNotesToBaseDialog(QDialog):
    """Pozwala wybrać pliki z Inbox i/lub dysku i automatycznie dodać je do bazy wiedzy."""

    def __init__(
        self,
        base_name: str,
        inbox_dir: Path,
        *,
        ai_available: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.base_name = base_name
        self.inbox_dir = inbox_dir
        self._external_files: list[Path] = []
        self.selected_files: list[Path] = []
        self.use_ai: bool = ai_available

        self.setWindowTitle(f"Dodaj notatki — {base_name}")
        self.resize(560, 520)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        # Nagłówek
        header = QHBoxLayout()
        header.setSpacing(8)
        ico = QLabel()
        ico.setPixmap(svg_icon("folder", "#a78bfa", 20).pixmap(20, 20))
        header.addWidget(ico)
        title = QLabel(f"Dodaj notatki do bazy: {base_name}")
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f4f5f9;")
        header.addWidget(title, 1)
        root.addLayout(header)

        # Sekcja 1: Inbox
        inbox_card = QFrame()
        inbox_card.setProperty("class", "subCard")
        in_lay = QVBoxLayout(inbox_card)
        in_lay.setContentsMargins(12, 10, 12, 10)
        in_lay.setSpacing(8)

        in_header = QHBoxLayout()
        in_title = QLabel("Pliki z Inbox (surowe)")
        in_title.setStyleSheet("font-size: 12.5px; font-weight: 700; color: #e6e8f0;")
        in_header.addWidget(in_title)
        in_header.addStretch()

        sel_all_btn = QPushButton("Zaznacz wszystkie")
        sel_all_btn.setProperty("class", "secondary")
        sel_all_btn.clicked.connect(lambda: self._set_all_inbox_checked(True))
        in_header.addWidget(sel_all_btn)

        clear_btn = QPushButton("Wyczyść")
        clear_btn.setProperty("class", "secondary")
        clear_btn.clicked.connect(lambda: self._set_all_inbox_checked(False))
        in_header.addWidget(clear_btn)
        in_lay.addLayout(in_header)

        self.inbox_list = QListWidget()
        self.inbox_list.setStyleSheet(
            "QListWidget { background-color: #141518; border: 1px solid #282a31; "
            "border-radius: 6px; padding: 4px; color: #e6e8f0; }"
        )
        self._populate_inbox()
        self.inbox_list.itemChanged.connect(lambda _item: self._update_submit_state())
        in_lay.addWidget(self.inbox_list, stretch=1)
        root.addWidget(inbox_card, stretch=3)

        # Sekcja 2: Pliki z urządzenia
        dev_card = QFrame()
        dev_card.setProperty("class", "subCard")
        dev_lay = QVBoxLayout(dev_card)
        dev_lay.setContentsMargins(12, 10, 12, 10)
        dev_lay.setSpacing(8)

        dev_header = QHBoxLayout()
        dev_title = QLabel("Pliki z urządzenia")
        dev_title.setStyleSheet("font-size: 12.5px; font-weight: 700; color: #e6e8f0;")
        dev_header.addWidget(dev_title)
        dev_header.addStretch()

        self.pick_device_btn = QPushButton("Wybierz z urządzenia...")
        self.pick_device_btn.setIcon(svg_icon("download", "#7dd3fc", 14))
        self.pick_device_btn.setIconSize(icon_size(14))
        self.pick_device_btn.setProperty("class", "secondary")
        self.pick_device_btn.clicked.connect(self._pick_external_files)
        dev_header.addWidget(self.pick_device_btn)

        self.remove_device_btn = QPushButton("Usuń")
        self.remove_device_btn.setIcon(svg_icon("trash-2", "#fca5a5", 13))
        self.remove_device_btn.setIconSize(icon_size(13))
        self.remove_device_btn.setProperty("class", "secondary")
        self.remove_device_btn.clicked.connect(self._remove_selected_external)
        dev_header.addWidget(self.remove_device_btn)
        dev_lay.addLayout(dev_header)

        self.external_list = QListWidget()
        self.external_list.setMaximumHeight(110)
        self.external_list.setStyleSheet(
            "QListWidget { background-color: #141518; border: 1px solid #282a31; "
            "border-radius: 6px; padding: 4px; color: #e6e8f0; }"
        )
        dev_lay.addWidget(self.external_list)
        root.addWidget(dev_card, stretch=1)

        # Przyciski końcowe
        footer = QHBoxLayout()
        self.summary_label = QLabel("Wybrano plików: 0")
        self.summary_label.setStyleSheet("color: #9ea4b8; font-size: 12px;")
        footer.addWidget(self.summary_label, 1)

        cancel_btn = QPushButton("Anuluj")
        cancel_btn.setProperty("class", "secondary")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self.submit_btn = QPushButton("Dodaj wybrane notatki")
        self.submit_btn.setIcon(svg_icon("sparkles", "#ffffff", 14))
        self.submit_btn.setIconSize(icon_size(14))
        self.submit_btn.setProperty("class", "primary")
        self.submit_btn.clicked.connect(self._on_submit)
        footer.addWidget(self.submit_btn)
        root.addLayout(footer)

        self._update_submit_state()

    def _populate_inbox(self) -> None:
        self.inbox_list.clear()
        if not self.inbox_dir.exists():
            return
        files = sorted(
            (
                f
                for f in self.inbox_dir.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS
            ),
            key=lambda p: p.name.lower(),
        )
        for path in files:
            size_str = _format_size(path.stat().st_size)
            item = QListWidgetItem(f"{path.name}   ({size_str})")
            item.setIcon(_file_icon(path, 14))
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setFlags(
                item.flags()
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsEnabled
            )
            item.setCheckState(Qt.CheckState.Unchecked)
            self.inbox_list.addItem(item)

    def _set_all_inbox_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.inbox_list.count()):
            item = self.inbox_list.item(i)
            if item is not None:
                item.setCheckState(state)

    def _pick_external_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Wybierz pliki z urządzenia",
            "",
            "Obsługiwane pliki (*.txt *.md *.markdown *.docx *.pdf *.csv *.xlsx *.pptx *.png *.jpg *.jpeg *.webp *.bmp);;"
            "Dokumenty (*.txt *.md *.markdown *.docx *.pdf *.csv *.xlsx *.pptx);;"
            "Obrazy (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        existing = {p.resolve() for p in self._external_files}
        for raw in paths:
            p = Path(raw).resolve()
            if p not in existing and p.is_file():
                existing.add(p)
                self._external_files.append(p)
                size_str = _format_size(p.stat().st_size)
                item = QListWidgetItem(f"{p.name}   ({size_str})")
                item.setIcon(_file_icon(p, 14))
                item.setData(Qt.ItemDataRole.UserRole, str(p))
                item.setToolTip(str(p))
                self.external_list.addItem(item)
        self._update_submit_state()

    def _remove_selected_external(self) -> None:
        row = self.external_list.currentRow()
        if row < 0:
            return
        item = self.external_list.takeItem(row)
        if item is not None:
            raw = str(item.data(Qt.ItemDataRole.UserRole) or "")
            self._external_files = [
                p for p in self._external_files if str(p) != raw
            ]
        self._update_submit_state()

    def _collect_selected_paths(self) -> list[Path]:
        result: list[Path] = []
        seen: set[Path] = set()
        for i in range(self.inbox_list.count()):
            item = self.inbox_list.item(i)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                p = Path(str(item.data(Qt.ItemDataRole.UserRole) or "")).resolve()
                if p.is_file() and p not in seen:
                    seen.add(p)
                    result.append(p)
        for p in self._external_files:
            rp = p.resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                result.append(rp)
        return result

    def _update_submit_state(self) -> None:
        count = len(self._collect_selected_paths())
        self.summary_label.setText(f"Wybrano plików: {count}")
        self.submit_btn.setEnabled(count > 0)

    def _on_submit(self) -> None:
        selected = self._collect_selected_paths()
        if not selected:
            return
        self.selected_files = selected
        self.accept()
