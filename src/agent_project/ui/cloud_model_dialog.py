"""Ujednolicone okno dodawania nowego modelu (Gemini, OpenRouter, GGUF, lokalny serwer)."""

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from agent_project.llm import (
    GEMINI_DEFAULT_MODELS,
    OPENROUTER_DEFAULT_MODELS,
    get_gemini_key_status,
    get_openrouter_key_status,
    save_provider_api_key,
)
from agent_project.ui.icon_utils import icon_size, svg_icon


class AddCloudModelDialog(QDialog):
    """Pop-up dodawania dowolnego modelu bez wyświetlania fragmentów kluczy API."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        default_server_url: str = "http://localhost:11434/v1",
        default_server_model: str = "gemma",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dodaj nowy model")
        self.resize(520, 310)
        self.setModal(True)

        self.added_provider: str | None = None
        self.added_model: str | None = None
        self.added_server_url: str | None = None
        self.open_gguf_manager = False
        self.open_openrouter_catalog = False

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        top_form = QFormLayout()
        top_form.setSpacing(10)
        self.provider_combo = QComboBox()
        self.provider_combo.addItem("Google Gemini (API)", userData="gemini")
        self.provider_combo.addItem("OpenRouter (API)", userData="openrouter")
        self.provider_combo.addItem("Lokalny plik (.gguf)", userData="gguf")
        self.provider_combo.addItem(
            "Lokalny serwer (Ollama / LM Studio)", userData="local_server"
        )
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        top_form.addRow("Typ / pochodzenie modelu:", self.provider_combo)
        root.addLayout(top_form)

        self.stack = QStackedWidget()

        # --- Panel 0: API (Gemini / OpenRouter) ---
        api_page = QWidget()
        api_form = QFormLayout(api_page)
        api_form.setContentsMargins(0, 4, 0, 0)
        api_form.setSpacing(10)

        self.key_status_lbl = QLabel("")
        self.key_status_lbl.setWordWrap(True)
        api_form.addRow("Status w .env:", self.key_status_lbl)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        api_form.addRow("Model:", self.model_combo)

        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText(
            "Wklej klucz API (zostaw puste, jeśli klucz jest już w .env)..."
        )
        api_form.addRow("Klucz API:", self.api_key_input)

        self.catalog_btn = QPushButton("Przeglądaj katalog modeli OpenRouter...")
        self.catalog_btn.setIcon(svg_icon("globe", "#22ff7a", 14))
        self.catalog_btn.setIconSize(icon_size(14))
        self.catalog_btn.setProperty("class", "secondary")
        self.catalog_btn.clicked.connect(self._request_openrouter_catalog)
        api_form.addRow("", self.catalog_btn)
        self.stack.addWidget(api_page)

        # --- Panel 1: Lokalny plik GGUF ---
        gguf_page = QWidget()
        gguf_layout = QVBoxLayout(gguf_page)
        gguf_layout.setContentsMargins(0, 6, 0, 0)
        gguf_layout.setSpacing(10)
        gguf_info = QLabel(
            "Lokalne modele .gguf przechowywane są w folderze models/ (ignorowanym przez Git). "
            "Możesz zaimportować plik z dysku lub pobrać nowy model."
        )
        gguf_info.setWordWrap(True)
        gguf_info.setProperty("class", "muted")
        gguf_layout.addWidget(gguf_info)

        gguf_btn = QPushButton("Importuj / Pobierz plik .gguf...")
        gguf_btn.setIcon(svg_icon("download", "#39ff88", 14))
        gguf_btn.setIconSize(icon_size(14))
        gguf_btn.clicked.connect(self._request_gguf_manager)
        gguf_layout.addWidget(gguf_btn)
        gguf_layout.addStretch()
        self.stack.addWidget(gguf_page)

        # --- Panel 2: Lokalny serwer API ---
        srv_page = QWidget()
        srv_layout = QVBoxLayout(srv_page)
        srv_layout.setContentsMargins(0, 4, 0, 0)
        srv_layout.setSpacing(8)

        preset_row = QHBoxLayout()
        ollama_btn = QPushButton("Ollama (11434)")
        ollama_btn.setProperty("class", "chip")
        ollama_btn.clicked.connect(
            lambda: self._apply_server_preset("http://localhost:11434/v1", "gemma")
        )
        preset_row.addWidget(ollama_btn)
        lms_btn = QPushButton("LM Studio (1234)")
        lms_btn.setProperty("class", "chip")
        lms_btn.clicked.connect(
            lambda: self._apply_server_preset("http://localhost:1234/v1", "local-model")
        )
        preset_row.addWidget(lms_btn)
        preset_row.addStretch()
        srv_layout.addLayout(preset_row)

        srv_form = QFormLayout()
        srv_form.setSpacing(8)
        self.server_url_input = QLineEdit(default_server_url)
        srv_form.addRow("Base URL:", self.server_url_input)
        self.server_model_input = QLineEdit(default_server_model)
        srv_form.addRow("Nazwa modelu:", self.server_model_input)
        srv_layout.addLayout(srv_form)
        self.stack.addWidget(srv_page)

        root.addWidget(self.stack, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        cancel_btn = QPushButton("Anuluj")
        cancel_btn.setProperty("class", "secondary")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self.submit_btn = QPushButton("Dodaj model")
        self.submit_btn.setIcon(svg_icon("circle-check", "#ffffff", 14))
        self.submit_btn.setIconSize(icon_size(14))
        self.submit_btn.clicked.connect(self._submit)
        footer.addWidget(self.submit_btn)
        root.addLayout(footer)

        self._on_provider_changed()

    def _has_existing_key(self, provider: str) -> bool:
        if provider == "gemini":
            return get_gemini_key_status()[0]
        return get_openrouter_key_status()[0]

    def _apply_server_preset(self, url: str, model: str) -> None:
        self.server_url_input.setText(url)
        self.server_model_input.setText(model)

    def _request_gguf_manager(self) -> None:
        self.open_gguf_manager = True
        self.accept()

    def _request_openrouter_catalog(self) -> None:
        self.open_openrouter_catalog = True
        self.accept()

    def _on_provider_changed(self) -> None:
        provider = str(self.provider_combo.currentData() or "gemini")
        if provider in {"gemini", "openrouter"}:
            self.stack.setCurrentIndex(0)
            self.submit_btn.setVisible(True)
            has_key = self._has_existing_key(provider)
            if has_key:
                self.key_status_lbl.setText(
                    "<span style='color:#00e65c; font-weight:600;'>Klucz zapisany w .env</span> "
                    "(pole poniżej możesz zostawić puste)"
                )
            else:
                self.key_status_lbl.setText(
                    "<span style='color:#fbbf24; font-weight:600;'>Brak klucza w .env</span> "
                    "— wklej go poniżej"
                )
            presets = (
                GEMINI_DEFAULT_MODELS
                if provider == "gemini"
                else OPENROUTER_DEFAULT_MODELS
            )
            self.model_combo.clear()
            for model_id, _desc in presets:
                self.model_combo.addItem(model_id)
            self.catalog_btn.setVisible(provider == "openrouter")
        elif provider == "gguf":
            self.stack.setCurrentIndex(1)
            self.submit_btn.setVisible(False)
        else:
            self.stack.setCurrentIndex(2)
            self.submit_btn.setVisible(True)

    def _submit(self) -> None:
        provider = str(self.provider_combo.currentData() or "gemini")
        if provider == "local_server":
            url = self.server_url_input.text().strip()
            model_id = self.server_model_input.text().strip()
            if not url or not model_id:
                QMessageBox.warning(
                    self,
                    "Brak danych serwera",
                    "Podaj Base URL oraz nazwę modelu lokalnego serwera.",
                )
                return
            self.added_provider = "local_server"
            self.added_server_url = url
            self.added_model = model_id
            self.accept()
            return

        model_id = self.model_combo.currentText().strip()
        raw_key = self.api_key_input.text().strip()
        if not model_id:
            QMessageBox.warning(self, "Brak modelu", "Wybierz lub wpisz ID modelu.")
            return
        if not raw_key and not self._has_existing_key(provider):
            QMessageBox.warning(
                self,
                "Brak klucza API",
                f"Dla dostawcy '{provider}' nie ma jeszcze klucza w .env. Wklej klucz API.",
            )
            return
        if raw_key:
            try:
                save_provider_api_key(provider, raw_key, model=model_id)
            except Exception as err:
                QMessageBox.warning(self, "Błąd zapisu .env", str(err))
                return
        self.added_provider = provider
        self.added_model = model_id
        self.accept()
