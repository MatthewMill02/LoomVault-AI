"""Domenowe narzędzia dla agenta LoomVault AI z podziałem uprawnień i walidacją Pydantic.

Ten sam zestaw funkcji domenowych jest współdzielony przez pętlę agenta (AgentRunner),
interfejs PySide6 oraz lokalny serwer MCP (src/agent_project/mcp_server.py).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DEFAULT_VAULT_DIR = Path("data/vault").resolve()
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
        description="Nazwa pliku notatki do odczytania (np. 'Sieci_Neuronowe.md').",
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
        description="Nazwa nowej notatki Markdown (np. 'Notatka_Seminarium.md').",
    )
    content: str = Field(
        min_length=1,
        description="Pełna treść nowej notatki w formacie Markdown.",
    )


class AppendVaultSectionArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(
        min_length=1,
        description="Nazwa istniejącej notatki, do której dopisać sekcję.",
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
        description="Nazwa notatki do usunięcia. Wymaga fizycznego potwierdzenia użytkownika po stronie aplikacji.",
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


def _check_note_extension(path: Path) -> None:
    if path.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
        raise PermissionError(
            f"Niedozwolone rozszerzenie pliku '{path.suffix}'. "
            f"Dozwolone: {', '.join(sorted(ALLOWED_NOTE_EXTENSIONS))}"
        )


# ----------------------------------------------------------------------
# Narzędzia 1: READ-ONLY (odczyt i wyszukiwanie)
# ----------------------------------------------------------------------
def list_vault_notes(vault_dir: Path | None = None) -> list[str]:
    """Zwraca alfabetyczną listę dostępnych notatek Markdown w katalogu vault."""
    base_dir = vault_dir or DEFAULT_VAULT_DIR
    if not base_dir.exists():
        return []
    notes = [
        f.name
        for f in base_dir.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS
    ]
    return sorted(notes)


def read_vault_note(filename: str, vault_dir: Path | None = None) -> str:
    """Odczytuje i zwraca pełną zawartość konkretnej notatki w vault."""
    safe_path = _get_safe_vault_path(filename, vault_dir)
    if not safe_path.exists():
        return f"BŁĄD: Notatka '{filename}' nie istnieje w bazie wiedzy."
    return safe_path.read_text(encoding="utf-8")


def search_vault_notes(
    query: str, vault_dir: Path | None = None
) -> list[dict[str, Any]]:
    """Wyszukuje frazę (case-insensitive) w nazwach i treści notatek vault."""
    needle = query.strip().lower()
    if not needle:
        return []

    base_dir = vault_dir or DEFAULT_VAULT_DIR
    if not base_dir.exists():
        return []

    matches: list[dict[str, Any]] = []
    for f in sorted(base_dir.iterdir()):
        if not (f.is_file() and f.suffix.lower() in ALLOWED_NOTE_EXTENSIONS):
            continue
        text = f.read_text(encoding="utf-8", errors="replace")
        matching_lines = [
            {"line": idx, "text": line.strip()}
            for idx, line in enumerate(text.splitlines(), start=1)
            if needle in line.lower()
        ]
        if needle in f.name.lower() or matching_lines:
            matches.append(
                {
                    "filename": f.name,
                    "matches_in_name": needle in f.name.lower(),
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
    try:
        safe_path = _get_safe_vault_path(filename, vault_dir)
        _check_note_extension(safe_path)
    except PermissionError as err:
        return ToolResult(
            status="permission_denied",
            tool="create_vault_note",
            category="reversible_write",
            message=str(err),
        )

    if safe_path.exists():
        return ToolResult(
            status="already_exists",
            tool="create_vault_note",
            category="reversible_write",
            message=(
                f"Notatka '{filename}' już istnieje. Użyj append_vault_section, "
                "aby bezpiecznie dopisać do niej nową sekcję."
            ),
            data={"filename": safe_path.name},
        )

    safe_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.rstrip() + "\n"
    safe_path.write_text(normalized, encoding="utf-8")

    return ToolResult(
        status="ok",
        tool="create_vault_note",
        category="reversible_write",
        message=f"Utworzono nową notatkę '{safe_path.name}'.",
        data={
            "filename": safe_path.name,
            "bytes_written": len(normalized.encode("utf-8")),
        },
    )


def append_vault_section(
    filename: str, heading: str, content: str, vault_dir: Path | None = None
) -> ToolResult:
    """Dopisuje nową sekcję Markdown do istniejącej notatki."""
    try:
        safe_path = _get_safe_vault_path(filename, vault_dir)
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

    clean_heading = heading.strip().lstrip("#").strip()
    clean_content = content.strip()
    existing = safe_path.read_text(encoding="utf-8")

    if clean_content and clean_content in existing:
        return ToolResult(
            status="already_exists",
            tool="append_vault_section",
            category="reversible_write",
            message=(
                f"Podana treść już znajduje się w notatce '{safe_path.name}' — "
                "pominięto duplikat."
            ),
            data={"filename": safe_path.name, "heading": clean_heading},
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
        message=f"Dopisano sekcję '## {clean_heading}' do notatki '{safe_path.name}'.",
        data={
            "filename": safe_path.name,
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
    try:
        safe_path = _get_safe_vault_path(filename, vault_dir)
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

    size_before = safe_path.stat().st_size
    safe_path.unlink()
    return ToolResult(
        status="ok",
        tool="delete_vault_note",
        category="sensitive",
        message=f"Usunięto notatkę '{safe_path.name}'.",
        data={"filename": safe_path.name, "deleted_bytes": size_before},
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
            safe_path = _get_safe_vault_path(filename, vault_dir)
            if not safe_path.exists():
                return ToolResult(
                    status="not_found",
                    tool=name,
                    category=spec.category,
                    message=f"BŁĄD: Notatka '{filename}' nie istnieje w bazie wiedzy.",
                    data={"filename": filename},
                )
            content = safe_path.read_text(encoding="utf-8")
            return ToolResult(
                status="ok",
                tool=name,
                category=spec.category,
                message=content,
                data={"filename": safe_path.name, "length": len(content)},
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
