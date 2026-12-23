"""Lokalny dziennik zmian i mechanizm Undo/Diff dla operacji na bazie wiedzy vault.

Przechowuje migawki w ukrytym katalogu `<vault_dir>/.loomvault_history/`, dzięki czemu
operacje odwracalne (create, append, update_section, move/rename) można podejrzeć jako
diff i cofnąć bez ryzyka utraty treści.
"""

import difflib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

HISTORY_DIR_NAME = ".loomvault_history"
_MAX_HISTORY_ENTRIES = 100
_MAX_DIFF_LINES = 80


def _history_dir(vault_dir: Path) -> Path:
    return vault_dir.resolve() / HISTORY_DIR_NAME


def make_unified_diff(
    before: str | None,
    after: str | None,
    filename: str,
    max_lines: int = _MAX_DIFF_LINES,
) -> str:
    """Generuje krótki czytelny unified diff między stanem przed i po zmianie."""
    before_lines = (before or "").splitlines(keepends=True)
    after_lines = (after or "").splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=2,
        )
    )
    if len(diff) > max_lines:
        diff = diff[:max_lines] + [f"\n... (skrócono do {max_lines} linii)\n"]
    return "".join(diff).strip()


def record_vault_change(
    vault_dir: Path,
    *,
    action: str,
    filename: str,
    before_content: str | None,
    after_content: str | None,
    target_filename: str | None = None,
) -> dict[str, Any]:
    """Zapisuje migawkę zmiany odwracalnej w katalogu historii vault."""
    hdir = _history_dir(vault_dir)
    hdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    entry_id = f"{stamp}_{uuid4().hex[:6]}"
    diff_text = (
        f"rename {filename} -> {target_filename}"
        if target_filename and target_filename != filename
        else make_unified_diff(before_content, after_content, filename)
    )
    entry: dict[str, Any] = {
        "id": entry_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "action": action,
        "filename": filename,
        "target_filename": target_filename,
        "before_content": before_content,
        "after_content": after_content,
        "diff": diff_text,
    }
    (hdir / f"{entry_id}.json").write_text(
        json.dumps(entry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Przycięcie najstarszych wpisów
    files = sorted(hdir.glob("*.json"))
    if len(files) > _MAX_HISTORY_ENTRIES:
        for old in files[: len(files) - _MAX_HISTORY_ENTRIES]:
            old.unlink(missing_ok=True)
    return {
        "id": entry_id,
        "action": action,
        "filename": filename,
        "target_filename": target_filename,
        "diff": diff_text,
    }


def list_vault_history(
    vault_dir: Path,
    limit: int = 15,
) -> list[dict[str, Any]]:
    """Zwraca ostatnie zapisane zmiany (od najnowszej), bez pełnych treści plików."""
    hdir = _history_dir(vault_dir)
    if not hdir.exists():
        return []
    files = sorted(hdir.glob("*.json"), reverse=True)[: max(1, limit)]
    summary: list[dict[str, Any]] = []
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summary.append(
            {
                "id": raw.get("id", path.stem),
                "timestamp": raw.get("timestamp", ""),
                "action": raw.get("action", ""),
                "filename": raw.get("filename", ""),
                "target_filename": raw.get("target_filename"),
                "diff": raw.get("diff", ""),
            }
        )
    return summary


def undo_last_change(vault_dir: Path) -> dict[str, Any]:
    """Cofa ostatnią odwracalną zmianę w vault i usuwa wpis z historii."""
    base = vault_dir.resolve()
    hdir = _history_dir(base)
    if not hdir.exists():
        return {"ok": False, "message": "Brak historii zmian do cofnięcia."}

    files = sorted(hdir.glob("*.json"), reverse=True)
    if not files:
        return {"ok": False, "message": "Brak historii zmian do cofnięcia."}

    latest_path = files[0]
    raw = json.loads(latest_path.read_text(encoding="utf-8"))
    action = str(raw.get("action") or "")
    filename = str(raw.get("filename") or "")
    target_filename = raw.get("target_filename")
    before_content = raw.get("before_content")

    src_path = (base / filename).resolve()
    if not src_path.is_relative_to(base) or src_path == base:
        return {"ok": False, "message": "Nieprawidłowa ścieżka w wpisie historii."}

    if action == "move_vault_note" and target_filename:
        dst_path = (base / str(target_filename)).resolve()
        if not dst_path.is_relative_to(base) or dst_path == base:
            return {"ok": False, "message": "Nieprawidłowa ścieżka docelowa w historii."}
        if not dst_path.exists():
            return {
                "ok": False,
                "message": f"Nie można cofnąć przeniesienia — plik '{target_filename}' nie istnieje.",
            }
        src_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.rename(src_path)
        latest_path.unlink(missing_ok=True)
        return {
            "ok": True,
            "action": action,
            "filename": filename,
            "target_filename": target_filename,
            "message": f"Cofnięto przeniesienie: '{target_filename}' -> '{filename}'.",
        }

    if before_content is None:
        # Cofnięcie utworzenia pliku
        if src_path.exists():
            src_path.unlink()
        latest_path.unlink(missing_ok=True)
        return {
            "ok": True,
            "action": action,
            "filename": filename,
            "message": f"Cofnięto utworzenie notatki '{filename}'.",
        }

    # Przywrócenie poprzedniej zawartości (append / update_section / delete)
    src_path.parent.mkdir(parents=True, exist_ok=True)
    src_path.write_text(str(before_content), encoding="utf-8")
    latest_path.unlink(missing_ok=True)
    return {
        "ok": True,
        "action": action,
        "filename": filename,
        "message": f"Przywrócono poprzednią wersję notatki '{filename}' (cofnięto {action}).",
    }
