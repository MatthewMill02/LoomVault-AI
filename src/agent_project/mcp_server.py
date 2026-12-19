"""Lokalny serwer Model Context Protocol (MCP) dla LoomVault AI.

Współdzieli dokładnie te same funkcje domenowe oraz deterministyczną warstwę kontroli
uprawnień z modułu `agent_project.tools` (zasada DRY).
"""

from pathlib import Path
from typing import Any

from mcp.server import MCPServer

from agent_project.tools import (
    DEFAULT_VAULT_DIR,
    ConfirmationCallback,
    execute_tool_structured,
)


def create_mcp_server(
    vault_dir: Path | None = None,
    confirmation_handler: ConfirmationCallback | None = None,
) -> MCPServer:
    """Tworzy instancję lokalnego serwera MCP wystawiającego narzędzia LoomVault AI."""
    target_vault = vault_dir or DEFAULT_VAULT_DIR
    server = MCPServer(
        name="loomvault-mcp",
        instructions=(
            "Narzędzia do bezpiecznego zarządzania bazą wiedzy Markdown (Obsidian vault). "
            "Operacje wrażliwe (delete_vault_note) wymagają jawnego potwierdzenia po stronie aplikacji."
        ),
    )

    @server.tool(
        name="list_vault_notes",
        description="[read_only] Zwraca listę notatek Markdown dostępnych w bazie wiedzy vault.",
    )
    def mcp_list_vault_notes() -> dict[str, Any]:
        return execute_tool_structured(
            "list_vault_notes", {}, vault_dir=target_vault
        ).model_dump()

    @server.tool(
        name="read_vault_note",
        description="[read_only] Odczytuje treść wskazanej notatki Markdown z vault.",
    )
    def mcp_read_vault_note(filename: str) -> dict[str, Any]:
        return execute_tool_structured(
            "read_vault_note", {"filename": filename}, vault_dir=target_vault
        ).model_dump()

    @server.tool(
        name="search_vault_notes",
        description="[read_only] Wyszukuje frazę w nazwach i treści notatek vault.",
    )
    def mcp_search_vault_notes(query: str) -> dict[str, Any]:
        return execute_tool_structured(
            "search_vault_notes", {"query": query}, vault_dir=target_vault
        ).model_dump()

    @server.tool(
        name="create_vault_note",
        description=(
            "[reversible_write] Tworzy nową notatkę Markdown. Nie nadpisuje istniejących "
            "plików (zwraca status already_exists)."
        ),
    )
    def mcp_create_vault_note(filename: str, content: str) -> dict[str, Any]:
        return execute_tool_structured(
            "create_vault_note",
            {"filename": filename, "content": content},
            vault_dir=target_vault,
        ).model_dump()

    @server.tool(
        name="append_vault_section",
        description=(
            "[reversible_write] Dopisuje nową sekcję Markdown do istniejącej notatki "
            "(zwraca not_found lub already_exists przy duplikacie)."
        ),
    )
    def mcp_append_vault_section(
        filename: str, heading: str, content: str
    ) -> dict[str, Any]:
        return execute_tool_structured(
            "append_vault_section",
            {"filename": filename, "heading": heading, "content": content},
            vault_dir=target_vault,
        ).model_dump()

    @server.tool(
        name="delete_vault_note",
        description=(
            "[sensitive] Usuwa notatkę z vault. Zawsze wymaga realnego potwierdzenia "
            "użytkownika po stronie aplikacji."
        ),
    )
    def mcp_delete_vault_note(filename: str) -> dict[str, Any]:
        return execute_tool_structured(
            "delete_vault_note",
            {"filename": filename},
            vault_dir=target_vault,
            confirmation_handler=confirmation_handler,
        ).model_dump()

    return server


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
