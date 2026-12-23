"""Lokalny serwer Model Context Protocol (MCP) dla LoomVault AI.

Współdzieli dokładnie te same funkcje domenowe oraz deterministyczną warstwę kontroli
uprawnień z modułu `agent_project.tools` (zasada DRY). Wszystkie narzędzia są
rejestrowane dynamicznie na podstawie `TOOL_SPECS`.
"""

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

from pydantic_core import PydanticUndefined

from agent_project.tools import (
    DEFAULT_INBOX_DIR,
    DEFAULT_VAULT_DIR,
    TOOL_SPECS,
    ConfirmationCallback,
    ToolSpec,
    execute_tool_structured,
)

MCP_SERVER_NAME = "loomvault-mcp"


def _make_mcp_tool_fn(
    spec: ToolSpec,
    *,
    vault_dir: Path,
    inbox_dir: Path,
    confirmation_handler: ConfirmationCallback | None,
):
    """Buduje funkcję Python o sygnaturze dopasowanej do modelu Pydantic `spec.args_model`."""

    def _tool_wrapper(**kwargs: Any) -> dict[str, Any]:
        return execute_tool_structured(
            spec.name,
            kwargs,
            vault_dir=vault_dir,
            confirmation_handler=(
                confirmation_handler if spec.category == "sensitive" else None
            ),
            inbox_dir=inbox_dir,
        ).model_dump()

    params: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {"return": dict[str, Any]}
    for field_name, field_info in spec.args_model.model_fields.items():
        ann = field_info.annotation if field_info.annotation is not None else Any
        annotations[field_name] = ann
        if field_info.is_required():
            default = inspect.Parameter.empty
        elif field_info.default is not PydanticUndefined:
            default = field_info.default
        elif field_info.default_factory is not None:
            default = field_info.default_factory()  # type: ignore[call-arg]
        else:
            default = None
        params.append(
            inspect.Parameter(
                name=field_name,
                kind=inspect.Parameter.KEYWORD_ONLY,
                default=default,
                annotation=ann,
            )
        )

    _tool_wrapper.__name__ = f"mcp_{spec.name}"
    _tool_wrapper.__qualname__ = f"mcp_{spec.name}"
    _tool_wrapper.__doc__ = spec.description
    _tool_wrapper.__annotations__ = annotations
    _tool_wrapper.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        parameters=params,
        return_annotation=dict[str, Any],
    )
    return _tool_wrapper


def create_mcp_server(
    vault_dir: Path | None = None,
    confirmation_handler: ConfirmationCallback | None = None,
    inbox_dir: Path | None = None,
) -> Any:
    """Tworzy instancję lokalnego serwera MCP wystawiającego wszystkie narzędzia z TOOL_SPECS."""
    from mcp.server import MCPServer

    target_vault = vault_dir or DEFAULT_VAULT_DIR
    target_inbox = inbox_dir or DEFAULT_INBOX_DIR
    server = MCPServer(
        name=MCP_SERVER_NAME,
        instructions=(
            "Narzędzia do bezpiecznego zarządzania bazą wiedzy Markdown (Obsidian vault), "
            "konwersji plików z folderu inbox oraz historii Undo/Diff. "
            "Operacje wrażliwe (delete_vault_note) wymagają jawnego potwierdzenia po stronie aplikacji."
        ),
    )

    for spec in TOOL_SPECS.values():
        fn = _make_mcp_tool_fn(
            spec,
            vault_dir=target_vault,
            inbox_dir=target_inbox,
            confirmation_handler=confirmation_handler,
        )
        server.add_tool(
            fn,
            name=spec.name,
            description=f"[{spec.category}] {spec.description}",
        )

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
