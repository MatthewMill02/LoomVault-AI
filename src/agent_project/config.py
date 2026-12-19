"""Lokalna konfiguracja użytkownika LoomVault AI (folder baz Obsidian i lista modeli API)."""

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VAULTS_ROOT = Path("data/vaults")
DEFAULT_SETTINGS_PATH = Path(".loomvault_settings.json")


@dataclass
class LoomVaultConfig:
    """Trwałe ustawienia lokalne (bez sekretów — klucze API są wyłącznie w .env)."""

    vaults_root: Path = DEFAULT_VAULTS_ROOT
    custom_cloud_models: list[dict[str, str]] = field(default_factory=list)

    def resolved_vaults_root(self) -> Path:
        path = self.vaults_root
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        return path


def load_config(settings_path: Path | None = None) -> LoomVaultConfig:
    """Wczytuje konfigurację z pliku JSON lub zwraca domyślne wartości."""
    target = settings_path or DEFAULT_SETTINGS_PATH
    if not target.exists():
        return LoomVaultConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            vaults_root = (
                Path(str(raw["vaults_root"]))
                if raw.get("vaults_root")
                else DEFAULT_VAULTS_ROOT
            )
            models_raw = raw.get("custom_cloud_models") or []
            custom_models = [
                {
                    "provider": str(item["provider"]).strip().lower(),
                    "model": str(item["model"]).strip(),
                }
                for item in models_raw
                if isinstance(item, dict) and item.get("provider") and item.get("model")
            ]
            return LoomVaultConfig(
                vaults_root=vaults_root,
                custom_cloud_models=custom_models,
            )
    except (OSError, json.JSONDecodeError):
        pass
    return LoomVaultConfig()


def save_config(
    config: LoomVaultConfig,
    settings_path: Path | None = None,
) -> Path:
    """Zapisuje konfigurację użytkownika w lokalnym pliku JSON."""
    target = settings_path or DEFAULT_SETTINGS_PATH
    payload = {
        "vaults_root": str(config.vaults_root),
        "custom_cloud_models": config.custom_cloud_models,
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target
