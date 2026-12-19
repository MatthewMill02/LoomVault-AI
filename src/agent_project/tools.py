"""Domenowe narzędzia dla agenta LoomVault AI z podziałem uprawnień i walidacją Pydantic.

Ten sam zestaw funkcji domenowych jest współdzielony przez pętlę agenta (AgentRunner),
interfejs PySide6 oraz lokalny serwer MCP (src/agent_project/mcp_server.py).
"""

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_VAULT_DIR = Path("data/vaults").resolve()
DEFAULT_INBOX_DIR = Path("data/inbox").resolve()
ALLOWED_NOTE_EXTENSIONS = {".md", ".markdown", ".txt"}

ToolCategory = Literal["read_only", "reversible_write", "sensitive"]
ToolStatus = Literal[
    "ok",
    "not_found",
    "already_exists",
    "confirmation_required",
    "denied",
    "invalid_arguments",
    "permission_denied",
    "error",
]
ConfirmationCallback = Callable[[str, dict[str, Any]], bool]


class ToolResult(BaseModel):
    """Ustrukturyzowany wynik wywołania narzędzia."""

    status: ToolStatus
    tool: str
    category: ToolCategory
    message: str
    data: dict[str, Any] = Field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False)


# ----------------------------------------------------------------------
# Schematy argumentów (extra="forbid" blokuje np. wstrzyknięcie confirmed=True)
# ----------------------------------------------------------------------
class ListVaultNotesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadVaultNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description=(
            "Ścieżka względna lub nazwa pliku notatki do odczytania "
            "(np. 'Podstawy_AI/Sieci_Neuronowe.md' lub 'Sieci_Neuronowe.md')."
        ),
    )


class SearchVaultNotesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(
        min_length=1,
        description="Fraza lub słowo kluczowe do wyszukania w treści notatek vault.",
    )


class CreateVaultNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description=(
            "Ścieżka względna nowej notatki Markdown "
            "(np. 'LoomVault_Docs/Notatka_Seminarium.md' lub 'Notatka_Seminarium.md')."
        ),
    )
    content: str = Field(
        min_length=1,
        description="Pełna treść nowej notatki w formacie Markdown.",
    )


class AppendVaultSectionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description=(
            "Ścieżka względna lub nazwa istniejącej notatki, do której dopisać sekcję "
            "(np. 'LoomVault_Docs/Protokol_MCP.md')."
        ),
    )
    heading: str = Field(
        min_length=1,
        description="Nagłówek nowej sekcji (bez znaków '#').",
    )
    content: str = Field(
        min_length=1,
        description="Treść sekcji do dopisania (może zawierać [[wikilinks]]).",
    )


class DeleteVaultNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description=(
            "Ścieżka względna lub nazwa notatki do usunięcia. "
            "Wymaga fizycznego potwierdzenia użytkownika po stronie aplikacji."
        ),
    )


class CreateVaultFolderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder_path: str = Field(
        min_length=1,
        description=(
            "Nazwa lub ścieżka względna nowego folderu bazy wiedzy "
            "(np. 'Big_Data' lub 'Studia/Big_Data')."
        ),
    )


class ListInboxNotesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadInboxNoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description=(
            "Nazwa surowego pliku w folderze data/inbox/ do odczytania "
            "(np. 'nowa_notatka_wyklad.txt' lub 'intersejsy.txt')."
        ),
    )


# ----------------------------------------------------------------------
# Sandboxing ścieżek (ochrona przed Path Traversal i kolizją prefiksów)
# ----------------------------------------------------------------------
def _get_safe_vault_path(filename: str, vault_dir: Path | None = None) -> Path:
    """Zwraca bezpieczną ścieżkę do pliku w Vault, zapobiegając Path Traversal."""
    if not filename or "\x00" in filename:
        raise PermissionError(f"Dostęp zablokowany: nieprawidłowa nazwa ({filename!r})")

    candidate = Path(filename)
    if candidate.is_absolute():
        raise PermissionError(
            f"Dostęp zablokowany: ścieżki bezwzględne są zabronione ({filename})"
        )

    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    target_path = (base_dir / candidate).resolve()

    if not target_path.is_relative_to(base_dir) or target_path == base_dir:
        raise PermissionError(
            f"Dostęp zablokowany: próba wyjścia poza katalog vault ({filename})"
        )
    return target_path


def _to_rel_posix(path: Path, base_dir: Path) -> str:
    """Zwraca ścieżkę względną POSIX względem katalogu vault (np. Baza/Notatka.md)."""
    return path.resolve().relative_to(base_dir.resolve()).as_posix()


def _resolve_existing_note_path(filename: str, vault_dir: Path | None = None) -> Path:
    """Bezpiecznie rozwiązuje istniejącą notatkę (ścieżka względna lub sama nazwa pliku).

    Jeśli użytkownik/model poda samą nazwę (np. 'Protokol_MCP.md'), a notatka znajduje
    się w podfolderze bazy (np. 'LoomVault_Docs/Protokol_MCP.md'), zostanie odnaleziona,
    o ile nazwa jest jednoznaczna. Wszelkie próby Path Traversal nadal rzucają PermissionError.
    """
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    safe_path = _get_safe_vault_path(filename, base_dir)
    if safe_path.exists():
        return safe_path

    # Fallback tylko dla samej nazwy pliku (bez separatorów katalogów)
    if "/" not in filename and "\\" not in filename and base_dir.exists():
        target_lower = filename.lower()
        matches = [
            f.resolve()
            for f in sorted(base_dir.rglob("*"))
            if f.is_file()
            and not any(part.startswith(".") for part in f.relative_to(base_dir).parts)
            and f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS
            and f.name.lower() == target_lower
        ]
        if len(matches) == 1:
            return matches[0]
    return safe_path


def _check_note_extension(path: Path) -> None:
    if path.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
        raise PermissionError(
            f"Niedozwolone rozszerzenie pliku '{path.suffix}'. "
            f"Dozwolone: {', '.join(sorted(ALLOWED_NOTE_EXTENSIONS))}"
        )


def _iter_vault_note_files(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []
    files: list[Path] = []
    for f in base_dir.rglob("*"):
        if not f.is_file():
            continue
        rel_parts = f.relative_to(base_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS:
            files.append(f)
    return sorted(files, key=lambda p: p.relative_to(base_dir).as_posix().lower())


# ----------------------------------------------------------------------
# Zarządzanie folderami baz wiedzy (wykorzystywane przez UI PPM)
# ----------------------------------------------------------------------
def list_vault_bases(vault_dir: Path | None = None) -> list[str]:
    """Zwraca posortowaną listę folderów baz wiedzy wewnątrz vaults_root."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    if not base_dir.exists():
        return []
    bases = [
        d.name for d in base_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    ]
    return sorted(bases, key=str.lower)


def create_vault_folder(folder_path: str, vault_dir: Path | None = None) -> ToolResult:
    """Tworzy nowy folder bazy wiedzy (lub podfolder) w bezpiecznych granicach vaults_root."""
    try:
        safe_path = _get_safe_vault_path(folder_path, vault_dir)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="create_vault_folder",
            category="reversible_write",
            message=str(err),
        )

    if safe_path.exists():
        return ToolResult(
            status="already_exists",
            tool="create_vault_folder",
            category="reversible_write",
            message=f"Folder '{folder_path}' już istnieje.",
            data={"folder": folder_path},
        )

    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    safe_path.mkdir(parents=True, exist_ok=True)
    rel = _to_rel_posix(safe_path, base_dir)
    return ToolResult(
        status="ok",
        tool="create_vault_folder",
        category="reversible_write",
        message=f"Utworzono folder bazy wiedzy '{rel}'.",
        data={"folder": rel},
    )


def delete_vault_folder(folder_path: str, vault_dir: Path | None = None) -> ToolResult:
    """Usuwa folder bazy wiedzy z zawartością w bezpiecznych granicach vaults_root."""
    try:
        safe_path = _get_safe_vault_path(folder_path, vault_dir)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="delete_vault_folder",
            category="sensitive",
            message=str(err),
        )

    if not safe_path.exists() or not safe_path.is_dir():
        return ToolResult(
            status="not_found",
            tool="delete_vault_folder",
            category="sensitive",
            message=f"Folder '{folder_path}' nie istnieje.",
            data={"folder": folder_path},
        )

    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    rel = _to_rel_posix(safe_path, base_dir)
    shutil.rmtree(safe_path)
    return ToolResult(
        status="ok",
        tool="delete_vault_folder",
        category="sensitive",
        message=f"Usunięto folder bazy wiedzy '{rel}'.",
        data={"folder": rel},
    )


# ----------------------------------------------------------------------
# Narzędzia 1: READ-ONLY (odczyt i wyszukiwanie)
# ----------------------------------------------------------------------
def list_inbox_notes(inbox_dir: Path | None = None) -> list[str]:
    """Zwraca posortowaną listę surowych plików notatek (.md, .txt) w data/inbox/."""
    base_dir = (inbox_dir or DEFAULT_INBOX_DIR).resolve()
    if not base_dir.exists():
        return []
    return sorted(
        f.name
        for f in base_dir.iterdir()
        if f.is_file()
        and not f.name.startswith(".")
        and f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS
    )


def read_inbox_note(filename: str, inbox_dir: Path | None = None) -> str:
    """Bezpiecznie odczytuje surową notatkę z katalogu data/inbox/ (sandbox)."""
    base_dir = (inbox_dir or DEFAULT_INBOX_DIR).resolve()
    safe_path = _get_safe_vault_path(filename, base_dir)
    _check_note_extension(safe_path)
    if not safe_path.exists():
        return f"BŁĄD: Plik '{filename}' nie istnieje w katalogu inbox."
    return safe_path.read_text(encoding="utf-8", errors="replace")


def list_vault_notes(vault_dir: Path | None = None) -> list[str]:
    """Zwraca alfabetyczną listę ścieżek względnych notatek Markdown w vault."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    return [_to_rel_posix(f, base_dir) for f in _iter_vault_note_files(base_dir)]


def read_vault_note(filename: str, vault_dir: Path | None = None) -> str:
    """Odczytuje i zwraca pełną zawartość konkretnej notatki w vault."""
    safe_path = _resolve_existing_note_path(filename, vault_dir)
    if not safe_path.exists():
        return f"BŁĄD: Notatka '{filename}' nie istnieje w bazie wiedzy."
    return safe_path.read_text(encoding="utf-8")


def search_vault_notes(
    query: str, vault_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Wyszukuje frazę (case-insensitive) w nazwach, ścieżkach i treści notatek vault."""
    needle = query.strip().lower()
    if not needle:
        return []

    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    matches: list[dict[str, Any]] = []
    for f in _iter_vault_note_files(base_dir):
        rel = _to_rel_posix(f, base_dir)
        text = f.read_text(encoding="utf-8", errors="replace")
        matching_lines = [
            {"line": idx, "text": line.strip()}
            for idx, line in enumerate(text.splitlines(), start=1)
            if needle in line.lower()
        ]
        in_name = needle in rel.lower()
        if in_name or matching_lines:
            matches.append(
                {
                    "filename": rel,
                    "matches_in_name": in_name,
                    "matching_lines": matching_lines[:5],
                }
            )
    return matches


# ----------------------------------------------------------------------
# Narzędzia 2: REVERSIBLE WRITE (odwracalny zapis z walidacją stanu)
# ----------------------------------------------------------------------
def create_vault_note(
    filename: str, content: str, vault_dir: Path | None = None
) -> ToolResult:
    """Tworzy nową notatkę w vault; nie nadpisuje istniejących plików."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    try:
        safe_path = _get_safe_vault_path(filename, base_dir)
        _check_note_extension(safe_path)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="create_vault_note",
            category="reversible_write",
            message=str(err),
        )

    rel = _to_rel_posix(safe_path, base_dir)
    if safe_path.exists():
        return ToolResult(
            status="already_exists",
            tool="create_vault_note",
            category="reversible_write",
            message=(
                f"Notatka '{rel}' już istnieje. Użyj append_vault_section, "
                "aby bezpiecznie dopisać do niej nową sekcję."
            ),
            data={"filename": rel},
        )

    safe_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.rstrip() + "\n"
    safe_path.write_text(normalized, encoding="utf-8")

    return ToolResult(
        status="ok",
        tool="create_vault_note",
        category="reversible_write",
        message=f"Utworzono nową notatkę '{rel}'.",
        data={
            "filename": rel,
            "bytes_written": len(normalized.encode("utf-8")),
        },
    )


def append_vault_section(
    filename: str, heading: str, content: str, vault_dir: Path | None = None
) -> ToolResult:
    """Dopisuje nową sekcję Markdown do istniejącej notatki."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    try:
        safe_path = _resolve_existing_note_path(filename, base_dir)
        _check_note_extension(safe_path)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="append_vault_section",
            category="reversible_write",
            message=str(err),
        )

    if not safe_path.exists():
        return ToolResult(
            status="not_found",
            tool="append_vault_section",
            category="reversible_write",
            message=(
                f"Notatka '{filename}' nie istnieje. Użyj create_vault_note, "
                "jeśli chcesz utworzyć nowy wpis."
            ),
            data={"filename": filename},
        )

    rel = _to_rel_posix(safe_path, base_dir)
    clean_heading = heading.strip().lstrip("#").strip()
    clean_content = content.strip()
    existing = safe_path.read_text(encoding="utf-8")

    if clean_content and clean_content in existing:
        return ToolResult(
            status="already_exists",
            tool="append_vault_section",
            category="reversible_write",
            message=(
                f"Podana treść już znajduje się w notatce '{rel}' — pominięto duplikat."
            ),
            data={"filename": rel, "heading": clean_heading},
        )

    size_before = len(existing.encode("utf-8"))
    addition = f"\n\n## {clean_heading}\n\n{clean_content}\n"
    updated = existing.rstrip() + addition
    safe_path.write_text(updated, encoding="utf-8")
    size_after = len(updated.encode("utf-8"))

    return ToolResult(
        status="ok",
        tool="append_vault_section",
        category="reversible_write",
        message=f"Dopisano sekcję '## {clean_heading}' do notatki '{rel}'.",
        data={
            "filename": rel,
            "heading": clean_heading,
            "bytes_before": size_before,
            "bytes_after": size_after,
        },
    )


# ----------------------------------------------------------------------
# Narzędzia 3: SENSITIVE (wymaga potwierdzenia użytkownika po stronie kodu)
# ----------------------------------------------------------------------
def delete_vault_note(filename: str, vault_dir: Path | None = None) -> ToolResult:
    """Usuwa notatkę z vault. Wywoływać wyłącznie po potwierdzeniu użytkownika!"""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    try:
        safe_path = _resolve_existing_note_path(filename, base_dir)
        _check_note_extension(safe_path)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="delete_vault_note",
            category="sensitive",
            message=str(err),
        )

    if not safe_path.exists():
        return ToolResult(
            status="not_found",
            tool="delete_vault_note",
            category="sensitive",
            message=f"Notatka '{filename}' nie istnieje — nic nie usunięto.",
            data={"filename": filename},
        )

    rel = _to_rel_posix(safe_path, base_dir)
    size_before = safe_path.stat().st_size
    safe_path.unlink()
    return ToolResult(
        status="ok",
        tool="delete_vault_note",
        category="sensitive",
        message=f"Usunięto notatkę '{rel}'.",
        data={"filename": rel, "deleted_bytes": size_before},
    )


# ----------------------------------------------------------------------
# Rejestr narzędzi, schematy JSON i deterministyczna kontrola polityki
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSpec:
    name: str
    category: ToolCategory
    description: str
    args_model: type[BaseModel]


def _build_json_parameters(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema.pop("title", None)
    return schema


TOOL_SPECS: dict[str, ToolSpec] = {
    "list_vault_notes": ToolSpec(
        name="list_vault_notes",
        category="read_only",
        description="Zwraca listę wszystkich notatek Markdown (.md, .txt) w bazie wiedzy vault.",
        args_model=ListVaultNotesArgs,
    ),
    "read_vault_note": ToolSpec(
        name="read_vault_note",
        category="read_only",
        description="Odczytuje pełną zawartość wskazanej notatki z bazy wiedzy vault.",
        args_model=ReadVaultNoteArgs,
    ),
    "search_vault_notes": ToolSpec(
        name="search_vault_notes",
        category="read_only",
        description="Wyszukuje frazę lub słowo kluczowe w nazwach i treści notatek vault.",
        args_model=SearchVaultNotesArgs,
    ),
    "create_vault_note": ToolSpec(
        name="create_vault_note",
        category="reversible_write",
        description=(
            "Tworzy nową notatkę w vault. Nie nadpisuje istniejących plików "
            "(zwraca status already_exists, jeśli plik już istnieje)."
        ),
        args_model=CreateVaultNoteArgs,
    ),
    "append_vault_section": ToolSpec(
        name="append_vault_section",
        category="reversible_write",
        description=(
            "Dopisuje nową sekcję Markdown do istniejącej notatki (zwraca not_found, "
            "jeśli plik nie istnieje, lub already_exists przy duplikacie treści)."
        ),
        args_model=AppendVaultSectionArgs,
    ),
    "delete_vault_note": ToolSpec(
        name="delete_vault_note",
        category="sensitive",
        description=(
            "Operacja wrażliwa: usuwa wskazaną notatkę z vault. Wymaga fizycznego "
            "potwierdzenia użytkownika po stronie aplikacji Python."
        ),
        args_model=DeleteVaultNoteArgs,
    ),
    "create_vault_folder": ToolSpec(
        name="create_vault_folder",
        category="reversible_write",
        description=(
            "Tworzy nowy FOLDER bazy wiedzy (np. 'Big_Data') w katalogu baz. "
            "Używaj tego narzędzia zawsze, gdy użytkownik prosi o utworzenie nowej bazy wiedzy "
            "(baza wiedzy = folder, notatka = plik .md w środku)."
        ),
        args_model=CreateVaultFolderArgs,
    ),
    "list_inbox_notes": ToolSpec(
        name="list_inbox_notes",
        category="read_only",
        description="Zwraca listę surowych plików (.md, .markdown, .txt) w folderze data/inbox/.",
        args_model=ListInboxNotesArgs,
    ),
    "read_inbox_note": ToolSpec(
        name="read_inbox_note",
        category="read_only",
        description=(
            "Odczytuje pełną zawartość surowego pliku z folderu data/inbox/ "
            "(użyj przed utworzeniem notatki na podstawie pliku z inbox)."
        ),
        args_model=ReadInboxNoteArgs,
    ),
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": f"[{spec.category}] {spec.description}",
            "parameters": _build_json_parameters(spec.args_model),
        },
    }
    for spec in TOOL_SPECS.values()
]


def execute_tool_structured(
    name: str,
    arguments: dict[str, Any] | None = None,
    vault_dir: Path | None = None,
    confirmation_handler: ConfirmationCallback | None = None,
    inbox_dir: Path | None = None,
) -> ToolResult:
    """Deterministycznie waliduje uprawnienia, argumenty i zgodę użytkownika przed wykonaniem."""
    spec = TOOL_SPECS.get(name)
    if spec is None:
        return ToolResult(
            status="error",
            tool=name,
            category="read_only",
            message=f"BŁĄD: Nieznane lub niedozwolone narzędzie '{name}'.",
        )

    raw_args = arguments if isinstance(arguments, dict) else {}
    try:
        validated = spec.args_model.model_validate(raw_args)
    except ValidationError as err:
        return ToolResult(
            status="invalid_arguments",
            tool=name,
            category=spec.category,
            message=f"BŁĄD: Nieprawidłowe argumenty dla '{name}': {err.errors()}",
        )

    args_dict = validated.model_dump()

    # Bezwzględna bramka potwierdzenia dla narzędzi wrażliwych
    if spec.category == "sensitive":
        if confirmation_handler is None:
            return ToolResult(
                status="confirmation_required",
                tool=name,
                category=spec.category,
                message=(
                    f"Akcja wrażliwa '{name}' wymaga wyraźnego potwierdzenia użytkownika "
                    "po stronie aplikacji."
                ),
                data={"requested_arguments": args_dict},
            )
        if not confirmation_handler(name, args_dict):
            return ToolResult(
                status="denied",
                tool=name,
                category=spec.category,
                message=f"Użytkownik odrzucił wykonanie akcji wrażliwej '{name}'.",
                data={"requested_arguments": args_dict},
            )

    try:
        if name == "list_vault_notes":
            notes = list_vault_notes(vault_dir=vault_dir)
            return ToolResult(
                status="ok",
                tool=name,
                category=spec.category,
                message=("\n".join(notes) if notes else "Brak notatek w bazie wiedzy."),
                data={"notes": notes, "count": len(notes)},
            )
        if name == "read_vault_note":
            filename = args_dict["filename"]
            base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
            safe_path = _resolve_existing_note_path(filename, base_dir)
            if not safe_path.exists():
                return ToolResult(
                    status="not_found",
                    tool=name,
                    category=spec.category,
                    message=f"BŁĄD: Notatka '{filename}' nie istnieje w bazie wiedzy.",
                    data={"filename": filename},
                )
            rel = _to_rel_posix(safe_path, base_dir)
            content = safe_path.read_text(encoding="utf-8")
            return ToolResult(
                status="ok",
                tool=name,
                category=spec.category,
                message=content,
                data={"filename": rel, "length": len(content)},
            )
        if name == "search_vault_notes":
            query = args_dict["query"]
            matches = search_vault_notes(query=query, vault_dir=vault_dir)
            return ToolResult(
                status="ok" if matches else "not_found",
                tool=name,
                category=spec.category,
                message=(
                    f"Znaleziono {len(matches)} dopasowań dla '{query}'."
                    if matches
                    else f"Brak dopasowań dla frazy '{query}'."
                ),
                data={"query": query, "matches": matches, "count": len(matches)},
            )
        if name == "create_vault_note":
            return create_vault_note(
                filename=args_dict["filename"],
                content=args_dict["content"],
                vault_dir=vault_dir,
            )
        if name == "append_vault_section":
            return append_vault_section(
                filename=args_dict["filename"],
                heading=args_dict["heading"],
                content=args_dict["content"],
                vault_dir=vault_dir,
            )
        if name == "delete_vault_note":
            return delete_vault_note(
                filename=args_dict["filename"],
                vault_dir=vault_dir,
            )
        if name == "create_vault_folder":
            return create_vault_folder(
                folder_path=args_dict["folder_path"],
                vault_dir=vault_dir,
            )
        if name == "list_inbox_notes":
            notes = list_inbox_notes(inbox_dir=inbox_dir)
            return ToolResult(
                status="ok",
                tool=name,
                category=spec.category,
                message=("\n".join(notes) if notes else "Brak plików w inbox."),
                data={"notes": notes, "count": len(notes)},
            )
        if name == "read_inbox_note":
            filename = args_dict["filename"]
            base_inbox = (inbox_dir or DEFAULT_INBOX_DIR).resolve()
            safe_path = _get_safe_vault_path(filename, base_inbox)
            _check_note_extension(safe_path)
            if not safe_path.exists():
                return ToolResult(
                    status="not_found",
                    tool=name,
                    category=spec.category,
                    message=f"BŁĄD: Plik '{filename}' nie istnieje w inbox.",
                    data={"filename": filename},
                )
            content = safe_path.read_text(encoding="utf-8", errors="replace")
            return ToolResult(
                status="ok",
                tool=name,
                category=spec.category,
                message=content,
                data={"filename": f"inbox/{safe_path.name}", "length": len(content)},
            )
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool=name,
            category=spec.category,
            message=str(err),
        )
    except Exception as err:
        return ToolResult(
            status="error",
            tool=name,
            category=spec.category,
            message=f"BŁĄD wykonania '{name}': {err}",
        )

    return ToolResult(
        status="error",
        tool=name,
        category=spec.category,
        message=f"BŁĄD: Nieobsługiwane narzędzie '{name}'.",
    )


def execute_tool(
    name: str,
    arguments: dict[str, Any],
    vault_dir: Path | None = None,
    confirmation_handler: ConfirmationCallback | None = None,
) -> str:
    """Kompatybilny wrapper zwracający treść wiadomości tekstowej z execute_tool_structured."""
    result = execute_tool_structured(
        name=name,
        arguments=arguments,
        vault_dir=vault_dir,
        confirmation_handler=confirmation_handler,
    )
    return result.message
