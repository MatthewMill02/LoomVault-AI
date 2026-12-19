# Protokół MCP (Model Context Protocol)

Model Context Protocol (MCP) to otwarty standard umożliwiający udostępnianie narzędzi, zasobów i promptów z lokalnego serwera różnym aplikacjom agentowym.

## Architektura i zasada DRY
- W LoomVault AI serwer MCP znajduje się w `src/agent_project/mcp_server.py`.
- Wykorzystuje transport `stdio` i klasę `MCPServer`.
- Narzędzia MCP współdzielą dokładnie te same funkcje domenowe oraz warstwę kontroli polityki z `src/agent_project/tools.py` — nie implementujemy każdej akcji podwójnie.

## Udostępniane narzędzia
- **read_only:** `list_vault_notes`, `read_vault_note`, `search_vault_notes`.
- **reversible_write:** `create_vault_note`, `append_vault_section`.
- **sensitive:** `delete_vault_note` (zawsze wymaga jawnego potwierdzenia po stronie aplikacji).

## Powiązania
- Architektura ogólna: [[Architektura Agentowa]]
- Ochrona wykonania: [[Bezpieczeństwo Agentów]]
