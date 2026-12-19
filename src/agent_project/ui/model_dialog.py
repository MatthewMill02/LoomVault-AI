"""Okno dialogowe do zarządzania modelami OpenRouter oraz lokalnymi plikami GGUF."""

import shutil
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from agent_project.llm import (
    OPENROUTER_DEFAULT_MODELS,
    fetch_openrouter_models,
    get_openrouter_key_status,
)
from agent_project.ui.icon_utils import icon_size, svg_icon
from agent_project.ui.theme import DARK_THEME_QSS

PRESET_MODELS: dict[str, str] = {
    "SmolLM2 1.7B Instruct (Q4_K_M, ~1.0 GB) - Bardzo lekki": (
        "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/main/smollm2-1.7b-instruct-q4_k_m.gguf"
    ),
    "Qwen 2.5 1.5B Instruct (Q4_K_M, ~1.0 GB) - Szybki i dokładny": (
        "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    ),
    "Gemma 2 2B IT (Q4_K_M, ~1.6 GB) - Oficjalna rodzina Google": (
        "https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf"
    ),
}


class FileDownloadWorker(QObject):
    progress = Signal(int, str)  # procent, opis
    finished = Signal(Path)
    error = Signal(str)

    def __init__(self, url: str, destination: Path) -> None:
        super().__init__()
        self.url = url
        self.destination = destination
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def run(self) -> None:
        try:
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self.destination.with_suffix(".downloading")

            with urlopen(self.url) as response:
                total_size = int(response.headers.get("content-length", 0))
                downloaded = 0
                chunk_size = 1024 * 512  # 512 KB

                with temp_file.open("wb") as out_f:
                    while True:
                        if self._is_cancelled:
                            out_f.close()
                            if temp_file.exists():
                                temp_file.unlink()
                            self.error.emit("Pobieranie anulowane przez użytkownika.")
                            return

                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        downloaded += len(chunk)

                        if total_size > 0:
                            percent = int((downloaded / total_size) * 100)
                            mb_done = downloaded / (1024 * 1024)
                            mb_total = total_size / (1024 * 1024)
                            self.progress.emit(
                                percent,
                                f"Pobrano: {mb_done:.1f} MB / {mb_total:.1f} MB ({percent}%)",
                            )
                        else:
                            mb_done = downloaded / (1024 * 1024)
                            self.progress.emit(0, f"Pobrano: {mb_done:.1f} MB")

            if temp_file.exists():
                temp_file.replace(self.destination)
            self.finished.emit(self.destination)
        except Exception as e:
            self.error.emit(str(e))


class OpenRouterFetchWorker(QObject):
    """Pobiera katalog modeli z OpenRouter API w tle."""

    finished = Signal(list)
    error = Signal(str)

    def __init__(self, free_only: bool, tools_only: bool) -> None:
        super().__init__()
        self.free_only = free_only
        self.tools_only = tools_only

    def run(self) -> None:
        try:
            models = fetch_openrouter_models(
                free_only=self.free_only,
                tools_only=self.tools_only,
            )
            self.finished.emit(models)
        except Exception as e:
            self.error.emit(str(e))


class ModelManagerDialog(QDialog):
    model_added = Signal(Path)
    openrouter_model_selected = Signal(str)

    def __init__(self, models_dir: Path, parent=None, initial_tab: int = 0) -> None:
        super().__init__(parent)
        self.setWindowTitle("Zarządzaj Modelami (OpenRouter & GGUF) — LoomVault AI")
        self.resize(700, 520)
        self.setStyleSheet(DARK_THEME_QSS)
        self.models_dir = models_dir
        self._initial_tab = initial_tab

        self.worker_thread: QThread | None = None
        self.worker: FileDownloadWorker | None = None
        self.or_thread: QThread | None = None
        self.or_worker: OpenRouterFetchWorker | None = None

        self._or_models_cache: list[dict[str, Any]] = [
            {
                "id": m_id,
                "name": desc,
                "is_free": m_id == "openrouter/free" or m_id.endswith(":free"),
                "supports_tools": True,
            }
            for m_id, desc in OPENROUTER_DEFAULT_MODELS
        ]

        self._setup_ui()

    def _setup_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        self.tabs = QTabWidget()

        self.tabs.addTab(
            self._build_openrouter_tab(),
            svg_icon("cloud", "#7dd3fc", 15),
            "OpenRouter (Chmura)",
        )
        self.tabs.addTab(
            self._build_local_gguf_tab(),
            svg_icon("hard-drive", "#6ee7b7", 15),
            "Lokalne modele (.gguf)",
        )
        if 0 <= self._initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(self._initial_tab)

        root_layout.addWidget(self.tabs)

    def _build_openrouter_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        has_key, status_msg = get_openrouter_key_status()
        status_color = "#10b981" if has_key else "#ef4444"
        key_label = QLabel(
            f"<b>Status klucza OpenRouter (.env):</b> "
            f"<span style='color:{status_color};'>{status_msg}</span>"
        )
        layout.addWidget(key_label)

        filters_row = QHBoxLayout()
        self.free_only_cb = QCheckBox("Tylko darmowe (openrouter/free, :free)")
        self.free_only_cb.setChecked(True)
        filters_row.addWidget(self.free_only_cb)

        self.tools_only_cb = QCheckBox("Tylko z obsługą narzędzi (tools)")
        self.tools_only_cb.setChecked(True)
        filters_row.addWidget(self.tools_only_cb)

        self.fetch_or_btn = QPushButton("Pobierz listę z OpenRouter")
        self.fetch_or_btn.setIcon(svg_icon("refresh-cw", "#ffffff", 14))
        self.fetch_or_btn.setIconSize(icon_size(14))
        self.fetch_or_btn.clicked.connect(self._fetch_openrouter_catalog)
        filters_row.addWidget(self.fetch_or_btn)
        layout.addLayout(filters_row)

        self.or_search_input = QLineEdit()
        self.or_search_input.setPlaceholderText(
            "Filtruj modele (np. gemma, qwen, llama, free)..."
        )
        self.or_search_input.textChanged.connect(self._render_openrouter_list)
        layout.addWidget(self.or_search_input)

        self.or_models_list = QListWidget()
        self.or_models_list.itemClicked.connect(self._on_or_item_clicked)
        self.or_models_list.itemDoubleClicked.connect(self._confirm_openrouter_model)
        layout.addWidget(self.or_models_list)

        custom_row = QFormLayout()
        self.or_custom_input = QLineEdit()
        self.or_custom_input.setPlaceholderText(
            "Wybrany lub własny ID modelu (np. openrouter/free)"
        )
        self.or_custom_input.setText("openrouter/free")
        custom_row.addRow("Model ID:", self.or_custom_input)
        layout.addLayout(custom_row)

        self.or_status_label = QLabel(
            "Wskazówka: Kliknij 'Pobierz listę z OpenRouter', aby załadować pełny katalog."
        )
        layout.addWidget(self.or_status_label)

        btn_row = QHBoxLayout()
        self.use_or_btn = QPushButton("Aktywuj wybrany model OpenRouter")
        self.use_or_btn.setIcon(svg_icon("circle-check", "#ffffff", 15))
        self.use_or_btn.setIconSize(icon_size(15))
        self.use_or_btn.clicked.connect(self._confirm_openrouter_model)
        btn_row.addWidget(self.use_or_btn)

        close_or_btn = QPushButton("Zamknij")
        close_or_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_or_btn)
        layout.addLayout(btn_row)

        self._render_openrouter_list()
        return tab

    def _render_openrouter_list(self) -> None:
        query = self.or_search_input.text().strip().lower()
        self.or_models_list.clear()
        for item in self._or_models_cache:
            model_id = item["id"]
            name = item["name"]
            if query and query not in model_id.lower() and query not in name.lower():
                continue
            tools_tag = " [tools]" if item.get("supports_tools") else ""
            widget_item = QListWidgetItem(f"{model_id} — {name}{tools_tag}")
            if item.get("is_free"):
                widget_item.setIcon(svg_icon("badge-check", "#34d399", 15))
            else:
                widget_item.setIcon(svg_icon("credit-card", "#fbbf24", 15))
            widget_item.setData(Qt.ItemDataRole.UserRole, model_id)
            self.or_models_list.addItem(widget_item)

    def _on_or_item_clicked(self, item: QListWidgetItem) -> None:
        model_id = item.data(Qt.ItemDataRole.UserRole)
        if model_id:
            self.or_custom_input.setText(str(model_id))

    def _fetch_openrouter_catalog(self) -> None:
        self.fetch_or_btn.setEnabled(False)
        self.or_status_label.setText("Pobieranie katalogu modeli z OpenRouter API...")

        self.or_thread = QThread()
        self.or_worker = OpenRouterFetchWorker(
            free_only=self.free_only_cb.isChecked(),
            tools_only=self.tools_only_cb.isChecked(),
        )
        self.or_worker.moveToThread(self.or_thread)
        self.or_thread.started.connect(self.or_worker.run)
        self.or_worker.finished.connect(self._on_or_catalog_loaded)
        self.or_worker.error.connect(self._on_or_catalog_error)
        self.or_worker.finished.connect(self.or_thread.quit)
        self.or_worker.error.connect(self.or_thread.quit)
        self.or_thread.start()

    def _on_or_catalog_loaded(self, models: list[dict[str, Any]]) -> None:
        self.fetch_or_btn.setEnabled(True)
        if models:
            self._or_models_cache = models
            self._render_openrouter_list()
            self.or_status_label.setText(
                f"Załadowano {len(models)} modeli z OpenRouter API."
            )
        else:
            self.or_status_label.setText(
                "Brak modeli spełniających wybrane filtry. Spróbuj odznaczyć filtry."
            )

    def _on_or_catalog_error(self, err_msg: str) -> None:
        self.fetch_or_btn.setEnabled(True)
        self.or_status_label.setText(f"Błąd pobierania katalogu: {err_msg}")

    def _confirm_openrouter_model(self) -> None:
        model_id = self.or_custom_input.text().strip()
        if not model_id:
            QMessageBox.warning(
                self, "Brak nazwy modelu", "Wpisz lub wybierz ID modelu OpenRouter."
            )
            return
        self.openrouter_model_selected.emit(model_id)
        self.accept()

    def _build_local_gguf_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        info_label = QLabel(
            "<b>Wybierz lub pobierz lokalny model GGUF</b><br>"
            "Modele zapisywane są lokalnie w folderze <code>models/</code> i nie są wysyłane do repozytorium Git."
        )
        info_label.setWordWrap(True)
        layout.addWidget(info_label)

        # Sekcja 1: Dodaj istniejący plik z dysku
        disk_box = QHBoxLayout()
        self.import_btn = QPushButton("Wskaż plik .gguf na dysku...")
        self.import_btn.setIcon(svg_icon("folder", "#e6e8f0", 15))
        self.import_btn.setIconSize(icon_size(15))
        self.import_btn.clicked.connect(self._import_from_disk)
        disk_box.addWidget(self.import_btn)
        layout.addLayout(disk_box)

        layout.addWidget(QLabel("<hr style='border: 1px solid #3f3f46;'>"))
        layout.addWidget(QLabel("<b>Pobierz polecany lekki model z HuggingFace:</b>"))

        form = QFormLayout()
        self.preset_combo = QComboBox()
        for name in PRESET_MODELS:
            self.preset_combo.addItem(name)
        form.addRow("Polecane:", self.preset_combo)

        self.custom_url_input = QLineEdit()
        self.custom_url_input.setPlaceholderText(
            "Lub wklej bezpośredni URL do dowolnego pliku .gguf..."
        )
        form.addRow("Własny URL:", self.custom_url_input)

        layout.addLayout(form)

        # Pasek postępu
        self.progress_label = QLabel("Gotowy do pobierania.")
        layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # Przyciski akcji
        btn_box = QHBoxLayout()
        self.download_btn = QPushButton("Pobierz wybrany model")
        self.download_btn.setIcon(svg_icon("download", "#ffffff", 15))
        self.download_btn.setIconSize(icon_size(15))
        self.download_btn.clicked.connect(self._start_download)
        btn_box.addWidget(self.download_btn)

        self.cancel_btn = QPushButton("Anuluj")
        self.cancel_btn.clicked.connect(self._cancel_or_close)
        btn_box.addWidget(self.cancel_btn)

        layout.addLayout(btn_box)
        return tab

    def _import_from_disk(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Wybierz plik modelu GGUF",
            "",
            "Modele GGUF (*.gguf);;Wszystkie pliki (*.*)",
        )
        if not file_path:
            return

        source = Path(file_path)
        dest = self.models_dir / source.name

        if source.resolve() == dest.resolve():
            QMessageBox.information(
                self, "Informacja", "Model już znajduje się w folderze models/."
            )
            self.model_added.emit(dest)
            self.accept()
            return

        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            QMessageBox.information(
                self,
                "Sukces",
                f"Model '{source.name}' został pomyślnie zaimportowany do folderu models/.",
            )
            self.model_added.emit(dest)
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Błąd", f"Nie udało się skopiować modelu: {e}")

    def _start_download(self) -> None:
        custom_url = self.custom_url_input.text().strip()
        if custom_url:
            url = custom_url
            filename = url.split("/")[-1].split("?")[0] or "custom_model.gguf"
        else:
            preset_name = self.preset_combo.currentText()
            url = PRESET_MODELS[preset_name]
            filename = url.split("/")[-1]

        if not filename.endswith(".gguf"):
            filename += ".gguf"

        dest = self.models_dir / filename
        if dest.exists():
            reply = QMessageBox.question(
                self,
                "Plik istnieje",
                f"Plik '{filename}' już istnieje. Czy chcesz go pobrać ponownie?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.model_added.emit(dest)
                self.accept()
                return

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.download_btn.setEnabled(False)
        self.import_btn.setEnabled(False)
        self.cancel_btn.setText("Zatrzymaj pobieranie")

        self.worker_thread = QThread()
        self.worker = FileDownloadWorker(url, dest)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_download_finished)
        self.worker.error.connect(self._on_download_error)

        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error.connect(self.worker_thread.quit)

        self.worker_thread.start()

    def _on_progress(self, percent: int, text: str) -> None:
        self.progress_bar.setValue(percent)
        self.progress_label.setText(text)

    def _on_download_finished(self, dest: Path) -> None:
        self.progress_label.setText(f"Pobrano pomyślnie: {dest.name}")
        QMessageBox.information(
            self,
            "Pobieranie zakończone",
            f"Model {dest.name} jest gotowy do użycia!",
        )
        self.model_added.emit(dest)
        self.accept()

    def _on_download_error(self, err_msg: str) -> None:
        self.progress_label.setText(f"Błąd: {err_msg}")
        QMessageBox.critical(
            self, "Błąd pobierania", f"Nie udało się pobrać modelu:\n{err_msg}"
        )
        self.download_btn.setEnabled(True)
        self.import_btn.setEnabled(True)
        self.cancel_btn.setText("Anuluj")

    def _cancel_or_close(self) -> None:
        if self.worker:
            self.worker.cancel()
        self.reject()
