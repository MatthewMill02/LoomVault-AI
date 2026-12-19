# Stage 2 Architecture: Tool Control & Trust Boundary Diagram

This diagram illustrates what the probabilistic **LLM model** may request versus what the deterministic **Python application** validates, gates, and executes across both `AgentRunner` and the local **MCP Server** (sharing the exact same functions from `src/agent_project/tools.py`).

```mermaid
flowchart TD
    User["User Goal / CLI / PySide6 UI"] --> Agent["Bounded Agent Loop (max 12 steps)"]
    ExtClient["External MCP Client (stdio)"] --> MCP["Local MCP Server (src/agent_project/mcp_server.py)"]

    Agent -->|"Proposes tool_call (name + JSON args)"| Guard
    MCP -->|"Forwards tool request"| Guard

    subgraph TrustBoundary["Deterministic Python Control Layer (src/agent_project/tools.py)"]
        Guard{"1. Allowlist Check\n(TOOL_SPECS)"}
        Guard -->|"Unknown tool"| ErrUnknown["status: error"]
        Guard -->|"Allowed"| Validate{"2. Pydantic Schema\n(extra='forbid')"}
        Validate -->|"Invalid / forged confirmed=true"| ErrArgs["status: invalid_arguments"]
        Validate -->|"Valid"| Sandbox{"3. Path Sandbox\n(is_relative_to + ext)"}
        Sandbox -->|"Traversal / .py / absolute"| ErrPath["status: permission_denied"]
        Sandbox -->|"Safe vault path"| Category{"4. Tool Category"}

        Category -->|"read_only"| RO["list / read / search_vault_notes"]
        Category -->|"reversible_write"| RW["create_vault_note (already_exists)\nappend_vault_section (not_found)"]
        Category -->|"sensitive"| Confirm{"5. Real Human Confirmation\n(CLI prompt / Qt dialog)"}

        Confirm -->|"No handler"| ErrReq["status: confirmation_required"]
        Confirm -->|"User declined"| ErrDeny["status: denied"]
        Confirm -->|"User approved"| Sens["delete_vault_note"]
    end

    RO --> Obs["Structured ToolResult JSON\n(status, tool, category, message, data)"]
    RW --> Obs
    Sens --> Obs
    ErrUnknown --> Obs
    ErrArgs --> Obs
    ErrPath --> Obs
    ErrReq --> Obs
    ErrDeny --> Obs

    Obs --> Trace["JSONL Trace (traces/ & evidence/)\nmodel, provider, tokens, cost, latency, status"]
    Obs -->|"Observation changes next decision"| Agent
```

## Tool Permission Matrix

| Category | Tools | Deterministic Controls |
| :--- | :--- | :--- |
| `read_only` | `list_vault_notes`, `read_vault_note`, `search_vault_notes` | Allowlist, Pydantic validation, `is_relative_to` vault sandbox |
| `reversible_write` | `create_vault_note`, `append_vault_section` | All above + extension check (`.md`, `.markdown`, `.txt`) + state checks (`already_exists`, `not_found`) |
| `sensitive` | `delete_vault_note` | All above + `extra="forbid"` (blocks forged `confirmed=true`) + real application-side confirmation callback |
