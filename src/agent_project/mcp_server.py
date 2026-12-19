"""Lokalny serwer Model Context Protocol (MCP) dla LoomVault AI.

Współdzieli dokładnie te same funkcje domenowe oraz deterministyczną warstwę kontroli
uprawnień z modułu `agent_project.tools` (zasada DRY).
"""

import argparse
import sys
from pathlib import Path
from typing import Any

from agent_project.tools import (
    DEFAULT_INBOX_DIR,
    DEFAULT_VAULT_DIR,
    ConfirmationCallback,
    execute_tool_structured,
)

MCP_SERVER_NAME = "loomvault-mcp"


def create_mcp_server(
    vault_dir: Path | None = None,
    confirmation_handler: ConfirmationCallback | None = None,
    inbox_dir: Path | None = None,
) -> Any:
    """Tworzy instancję lokalnego serwera MCP wystawiającego narzędzia LoomVault AI."""
    from mcp.server import MCPServer

    target_vault = vault_dir or DEFAULT_VAULT_DIR
    target_inbox = inbox_dir or DEFAULT_INBOX_DIR
    server = MCPServer(
        name=MCP_SERVER_NAME,
        instructions=(
            "Narzędzia do bezpiecznego zarządzania bazą wiedzy Markdown (Obsidian vault) "
            "oraz odczytu surowych notatek z folderu inbox. "
            "Operacje wrażliwe (delete_vault_note) wymagają jawnego potwierdzenia po stronie aplikacji."
        ),
    )

    @server.tool(
        name="list_vault_notes",
        description="[read_only] Zwraca listę notatek Markdown dostępnych w bazie wiedzy vault.",
    )
    def mcp_list_vault_notes() -> dict[str, Any]:
        return execute_tool_structured(
            "list_vault_notes",
            {},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
        ).model_dump()

    @server.tool(
        name="read_vault_note",
        description="[read_only] Odczytuje treść wskazanej notatki Markdown z vault.",
    )
    def mcp_read_vault_note(filename: str) -> dict[str, Any]:
        return execute_tool_structured(
            "read_vault_note",
            {"filename": filename},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
        ).model_dump()

    @server.tool(
        name="search_vault_notes",
        description="[read_only] Wyszukuje frazę w nazwach i treści notatek vault.",
    )
    def mcp_search_vault_notes(query: str) -> dict[str, Any]:
        return execute_tool_structured(
            "search_vault_notes",
            {"query": query},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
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
            inbox_dir=target_inbox,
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
            inbox_dir=target_inbox,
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
            inbox_dir=target_inbox,
        ).model_dump()

    @server.tool(
        name="create_vault_folder",
        description=(
            "[reversible_write] Tworzy nowy folder bazy wiedzy (np. 'Big_Data') w katalogu baz."
        ),
    )
    def mcp_create_vault_folder(folder_path: str) -> dict[str, Any]:
        return execute_tool_structured(
            "create_vault_folder",
            {"folder_path": folder_path},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
        ).model_dump()

    @server.tool(
        name="list_inbox_notes",
        description="[read_only] Zwraca listę surowych plików (.md, .markdown, .txt) w folderze inbox.",
    )
    def mcp_list_inbox_notes() -> dict[str, Any]:
        return execute_tool_structured(
            "list_inbox_notes",
            {},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
        ).model_dump()

    @server.tool(
        name="read_inbox_note",
        description="[read_only] Odczytuje pełną zawartość surowego pliku z folderu inbox.",
    )
    def mcp_read_inbox_note(filename: str) -> dict[str, Any]:
        return execute_tool_structured(
            "read_inbox_note",
            {"filename": filename},
            vault_dir=target_vault,
            inbox_dir=target_inbox,
        ).model_dump()

    return server


def build_mcp_client_config(
    vault_dir: Path | None = None,
    inbox_dir: Path | None = None,
    python_executable: str | None = None,
) -> dict[str, Any]:
    """Buduje gotową konfigurację JSON (mcpServers) dla zewnętrznych klientów MCP."""
    args = ["-m", "agent_project.mcp_server"]
    if vault_dir is not None:
        args.extend(["--vault-dir", str(vault_dir.resolve())])
    if inbox_dir is not None:
        args.extend(["--inbox-dir", str(inbox_dir.resolve())])
    return {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "command": python_executable or sys.executable,
                "args": args,
            }
        }
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Lokalny serwer MCP (stdio) dla LoomVault AI."
    )
    parser.add_argument(
        "--vault-dir",
        type=Path,
        default=None,
        help="Ścieżka do katalogu baz wiedzy (domyślnie data/vaults).",
    )
    parser.add_argument(
        "--inbox-dir",
        type=Path,
        default=None,
        help="Ścieżka do katalogu surowych notatek inbox (domyślnie data/inbox).",
    )
    parsed = parser.parse_args(argv)
    server = create_mcp_server(
        vault_dir=parsed.vault_dir,
        inbox_dir=parsed.inbox_dir,
    )
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
