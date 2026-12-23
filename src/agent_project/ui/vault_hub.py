"""Główny panel baz wiedzy: karty wszystkich baz oraz akcje dla wybranej bazy."""

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from agent_project.tools import ALLOWED_NOTE_EXTENSIONS, list_vault_bases
from agent_project.ui.helpers import format_size
from agent_project.ui.icon_utils import icon_size, svg_icon, svg_pixmap
from agent_project.ui.vault_tree import NoteEditorDialog


class BaseCard(QFrame):
    """Klikalna karta reprezentująca jedną bazę wiedzy (podfolder w vaults_root)."""

    clicked = Signal(str)

    def __init__(
        self,
        base_name: str,
        note_count: int,
        total_bytes: int,
        last_modified: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.base_name = base_name
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(112)
        self.setStyleSheet(
            "BaseCard { background-color: #161a24; border: 1px solid #283042; "
            "border-radius: 10px; } "
            "BaseCard:hover { background-color: #1b2130; border-color: #00e65c; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)

        title = QLabel(base_name.replace("_", " "))
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 15px; font-weight: 700; color: #f0f3f8;")
        layout.addWidget(title)

        slug = QLabel(base_name)
        slug.setStyleSheet("font-size: 11px; color: #7e88a0;")
        layout.addWidget(slug)

        layout.addStretch(1)

        meta_word = (
            "notatka"
            if note_count == 1
            else ("notatki" if 2 <= note_count % 10 <= 4 and not 12 <= note_count % 100 <= 14 else "notatek")
        )
        meta = QLabel(f"{note_count} {meta_word}  -  {format_size(total_bytes)}")
        meta.setStyleSheet("font-size: 12px; color: #aeb8cc; font-weight: 500;")
        layout.addWidget(meta)

        date_lbl = QLabel(f"Ostatnia zmiana: {last_modified}")
        date_lbl.setStyleSheet("font-size: 11px; color: #768098;")
        layout.addWidget(date_lbl)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.base_name)
        super().mousePressEvent(event)


class _ActionButton(QPushButton):
    """Prosty przycisk akcji dla wybranej bazy wiedzy."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        *,
        icon_name: str = "file-plus",
        danger: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(64)
        border = "#61343a" if danger else "#2a3346"
        hover_border = "#8a4850" if danger else "#00e65c"
        bg = "#1e1619" if danger else "#161a24"
        hover_bg = "#281c20" if danger else "#1c2231"
        title_color = "#f0b6bc" if danger else "#eef1f7"
        ico_color = "#f0b6bc" if danger else "#00e65c"
        self.setStyleSheet(
            f"QPushButton {{ background-color: {bg}; border: 1px solid {border}; "
            f"border-radius: 8px; text-align: left; padding: 10px 14px; }} "
            f"QPushButton:hover {{ background-color: {hover_bg}; border-color: {hover_border}; }}"
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 8, 12, 8)
        outer.setSpacing(10)

        ico_lbl = QLabel()
        ico_lbl.setPixmap(svg_pixmap(icon_name, ico_color, 18))
        ico_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        outer.addWidget(ico_lbl, alignment=Qt.AlignmentFlag.AlignTop)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        t_lbl = QLabel(title)
        t_lbl.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {title_color};")
        t_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(t_lbl)

        s_lbl = QLabel(subtitle)
        s_lbl.setWordWrap(True)
        s_lbl.setStyleSheet("font-size: 11px; color: #8c96ad;")
        s_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(s_lbl)
        outer.addLayout(layout, stretch=1)


class VaultHubPanel(QWidget):
    """Lewy główny ekran aplikacji: wszystkie bazy wiedzy -> akcje wybranej bazy."""

    new_base_requested = Signal()
    action_requested = Signal(str, str)  # (base_name, action_key)
    undo_requested = Signal()
    base_selected = Signal(str)  # "" gdy widok wszystkich baz
    vault_changed = Signal()

    def __init__(self, vaults_root: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vaults_root = vaults_root.resolve()
        self.selected_base: str = ""
        self._build_ui()
        self.refresh()

    def set_vaults_root(self, new_root: Path) -> None:
        self.vaults_root = new_root.resolve()
        self.selected_base = ""
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 12, 14)
        root.setSpacing(0)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_overview_page())
        self.stack.addWidget(self._build_base_actions_page())
        root.addWidget(self.stack, stretch=1)

    def _build_overview_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(8)
        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Twoje bazy wiedzy")
        title.setStyleSheet("font-size: 18px; font-weight: 700; color: #f4f5f9;")
        sub = QLabel("Wybierz bazę, aby uruchomić akcję, albo utwórz nową.")
        sub.setStyleSheet("font-size: 12px; color: #8c96ad;")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        header.addLayout(title_box, stretch=1)

        undo_btn = QPushButton("Cofnij")
        undo_btn.setIcon(svg_icon("undo-2", "#dbe0ee", 14))
        undo_btn.setIconSize(icon_size(14))
        undo_btn.setProperty("class", "secondary")
        undo_btn.setToolTip("Cofa ostatnią odwracalną zmianę w bazie (Undo/Diff)")
        undo_btn.clicked.connect(self.undo_requested.emit)
        header.addWidget(undo_btn)

        refresh_btn = QPushButton("Odśwież")
        refresh_btn.setIcon(svg_icon("refresh-cw", "#dbe0ee", 14))
        refresh_btn.setIconSize(icon_size(14))
        refresh_btn.setProperty("class", "secondary")
        refresh_btn.clicked.connect(self.refresh)
        header.addWidget(refresh_btn)

        new_btn = QPushButton("Nowa baza")
        new_btn.setIcon(svg_icon("folder-plus", "#04140a", 15))
        new_btn.setIconSize(icon_size(15))
        new_btn.setStyleSheet(
            "QPushButton { background-color: #00d957; color: #04140a; "
            "border: 1px solid #39ff88; border-radius: 7px; padding: 8px 14px; font-weight: 600; } "
            "QPushButton:hover { background-color: #00e65c; }"
        )
        new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        new_btn.clicked.connect(self.new_base_requested.emit)
        header.addWidget(new_btn)
        layout.addLayout(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self.cards_container = QWidget()
        self.cards_grid = QGridLayout(self.cards_container)
        self.cards_grid.setContentsMargins(0, 4, 4, 4)
        self.cards_grid.setSpacing(12)
        self.cards_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        scroll.setWidget(self.cards_container)
        layout.addWidget(scroll, stretch=1)

        self.empty_label = QLabel(
            "Brak baz wiedzy w wybranym katalogu. Kliknij 'Nowa baza', aby rozpocząć."
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color: #8c96ad; padding: 32px; font-size: 13px;")
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)
        return page

    def _build_base_actions_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(10)
        back_btn = QPushButton("Wszystkie bazy")
        back_btn.setIcon(svg_icon("arrow-left", "#dbe0ee", 14))
        back_btn.setIconSize(icon_size(14))
        back_btn.setProperty("class", "secondary")
        back_btn.clicked.connect(self.show_overview)
        top.addWidget(back_btn)
        top.addStretch()

        undo_btn = QPushButton("Cofnij ostatnią zmianę")
        undo_btn.setIcon(svg_icon("undo-2", "#dbe0ee", 14))
        undo_btn.setIconSize(icon_size(14))
        undo_btn.setProperty("class", "secondary")
        undo_btn.clicked.connect(self.undo_requested.emit)
        top.addWidget(undo_btn)
        layout.addLayout(top)

        self.base_title_lbl = QLabel("")
        self.base_title_lbl.setStyleSheet("font-size: 20px; font-weight: 700; color: #f4f5f9;")
        layout.addWidget(self.base_title_lbl)

        self.base_stats_lbl = QLabel("")
        self.base_stats_lbl.setStyleSheet("font-size: 12px; color: #8c96ad;")
        layout.addWidget(self.base_stats_lbl)

        actions_grid = QGridLayout()
        actions_grid.setSpacing(10)
        actions = [
            (
                "add",
                "Dodaj informacje",
                "Przeciągnij pliki (.pdf, .docx, .csv, .xlsx, .pptx, .txt, obrazy) do bazy",
                "file-plus",
                False,
            ),
            (
                "extract",
                "Wyciągnij informacje",
                "Wyszukaj odpowiedzi i cytowania wyłącznie w tej bazie (RAG)",
                "search",
                False,
            ),
            (
                "analyze",
                "Analiza",
                "Sprawdź powiązania, martwe linki, tagi, luki i wnioski z bazy",
                "flask-conical",
                False,
            ),
            (
                "summarize",
                "Podsumowanie",
                "Utwórz zwięzłe podsumowanie notatek i wskazanych plików",
                "scroll-text",
                False,
            ),
            (
                "delete",
                "Usuń informacje",
                "Wybierz notatki do usunięcia (z potwierdzeniem i kopią Undo)",
                "trash-2",
                True,
            ),
        ]
        for idx, (key, title, desc, icon_name, danger) in enumerate(actions):
            btn = _ActionButton(title, desc, icon_name=icon_name, danger=danger)
            btn.clicked.connect(
                lambda _c, k=key: self.action_requested.emit(self.selected_base, k)
            )
            row = idx // 2
            col = idx % 2
            if idx == len(actions) - 1:
                actions_grid.addWidget(btn, row, 0, 1, 2)
            else:
                actions_grid.addWidget(btn, row, col)
        layout.addLayout(actions_grid)

        files_lbl = QLabel("Pliki w tej bazie (dwuklik otwiera podgląd / edytor):")
        files_lbl.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #aeb8cc; margin-top: 6px;"
        )
        layout.addWidget(files_lbl)

        self.base_files_list = QListWidget()
        self.base_files_list.setStyleSheet(
            "QListWidget { background-color: #131720; border: 1px solid #262c3b; "
            "border-radius: 8px; padding: 6px; }"
        )
        self.base_files_list.itemDoubleClicked.connect(self._open_file_item)
        layout.addWidget(self.base_files_list, stretch=1)
        return page

    def show_overview(self) -> None:
        self.selected_base = ""
        self.stack.setCurrentIndex(0)
        self.base_selected.emit("")
        self.refresh()

    def open_base(self, base_name: str) -> None:
        target = self.vaults_root / base_name
        if not target.exists() or not target.is_dir():
            self.show_overview()
            return
        self.selected_base = base_name
        self._populate_base_details(base_name)
        self.stack.setCurrentIndex(1)
        self.base_selected.emit(base_name)

    def _base_stats(self, base_dir: Path) -> tuple[int, int, str]:
        files = [
            p
            for p in base_dir.rglob("*")
            if p.is_file()
            and not any(part.startswith(".") for part in p.relative_to(base_dir).parts)
        ]
        total_bytes = sum(p.stat().st_size for p in files)
        if files:
            latest = max(p.stat().st_mtime for p in files)
            mod_str = datetime.fromtimestamp(latest).strftime("%Y-%m-%d %H:%M")
        else:
            mod_str = datetime.fromtimestamp(base_dir.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M"
            )
        return len(files), total_bytes, mod_str

    def _populate_base_details(self, base_name: str) -> None:
        base_dir = self.vaults_root / base_name
        self.base_title_lbl.setText(base_name.replace("_", " "))
        count, total_bytes, mod_str = self._base_stats(base_dir)
        self.base_stats_lbl.setText(
            f"Folder: {base_name}/   |   Plików: {count}   |   Rozmiar: {format_size(total_bytes)}   |   Zmiana: {mod_str}"
        )

        self.base_files_list.clear()
        files = sorted(
            (
                p
                for p in base_dir.rglob("*")
                if p.is_file()
                and not any(
                    part.startswith(".") for part in p.relative_to(base_dir).parts
                )
            ),
            key=lambda p: p.relative_to(base_dir).as_posix().lower(),
        )
        if not files:
            empty_it = QListWidgetItem("(baza jest pusta - kliknij 'Dodaj informacje')")
            empty_it.setFlags(Qt.ItemFlag.NoItemFlags)
            self.base_files_list.addItem(empty_it)
            return

        for p in files:
            rel = p.relative_to(base_dir).as_posix()
            item = QListWidgetItem(f"{rel}   ({format_size(p.stat().st_size)})")
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.base_files_list.addItem(item)

    def _open_file_item(self, item: QListWidgetItem) -> None:
        path: Path | None = item.data(Qt.ItemDataRole.UserRole)
        if path is None or not path.exists():
            return
        if path.suffix.lower() in ALLOWED_NOTE_EXTENSIONS:
            rel = path.relative_to(self.vaults_root).as_posix()
            dlg = NoteEditorDialog(path, rel, parent=self)
            if dlg.exec():
                self._populate_base_details(self.selected_base)
                self.vault_changed.emit()
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def refresh(self) -> None:
        while self.cards_grid.count():
            child = self.cards_grid.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()

        bases = list_vault_bases(self.vaults_root)
        self.empty_label.setVisible(not bases)
        cols = 2
        for idx, base_name in enumerate(bases):
            count, total_bytes, mod_str = self._base_stats(self.vaults_root / base_name)
            card = BaseCard(base_name, count, total_bytes, mod_str, parent=self)
            card.clicked.connect(self.open_base)
            self.cards_grid.addWidget(card, idx // cols, idx % cols)

        for col in range(cols):
            self.cards_grid.setColumnStretch(col, 1)

        if self.selected_base:
            if (self.vaults_root / self.selected_base).is_dir():
                self._populate_base_details(self.selected_base)
            else:
                self.show_overview()
