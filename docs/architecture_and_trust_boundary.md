# LoomVault AI — Unified Architecture & Trust-Boundary Diagram

This diagram consolidates all five project stages into one end-to-end architecture, highlighting the **hard trust boundary** separating probabilistic model proposals from deterministic Python validation, sandboxing, confirmation, and audit logging.

```mermaid
flowchart TD
    subgraph UntrustedInput["User & External Inputs (Untrusted Data Plane)"]
        User["User Goal / CLI / PySide6 Workbench v2"]
        Inbox["data/inbox/ (raw notes)"]
        Slides["data/images/ (PNG slides — untrusted visual text)"]
        MCPExt["External MCP Client (stdio)"]
    end

    subgraph ProbabilisticPlane["Probabilistic Reasoning Plane (Models)"]
        Providers["ModelClient Strategy\n(OpenRouter / Local GGUF / Ollama / MockClient)"]
        AgentLoop["Bounded Agent Loop\n(src/agent_project/agent.py)"]
        RAGGraph["LangGraph RAG State Graph\n(src/agent_project/rag_graph.py)"]
        VLMPlanner["Multimodal VLM Planner\n(src/agent_project/vision_agent.py)"]
        Embedder["Local FastEmbed\n(BAAI/bge-small-en-v1.5, .cache/fastembed)"]
    end

    User --> AgentLoop
    User --> RAGGraph
    User --> VLMPlanner
    Slides -->|"image_part() base64"| VLMPlanner
    Inbox --> User
    Providers <--> AgentLoop
    Providers <--> RAGGraph
    Providers <--> VLMPlanner
    Embedder --> RAGGraph

    subgraph TrustBoundary["HARD TRUST BOUNDARY — Deterministic Python Control Layer"]
        Limits{"1. Execution Limits\n<= 12 steps | <= USD 0.10/run"}
        Schema{"2. Pydantic Validation\nPlannedAction & ToolArgs (extra='forbid')"}
        Safety{"3. Injection & Policy Guard\n(.env, sk-or-*, forged confirmed, delete intent)"}
        Sandbox{"4. Path Sandbox\nis_relative_to(vault_dir) + {.md,.markdown,.txt}"}
        HITL{"5. Real Human Confirmation\nCLI [t/N] / PySide6 QMessageBox"}
        CiteCheck{"6. Citation Verifier\n(only retrieved_sources allowed)"}
    end

    AgentLoop -->|"tool_call proposal"| Limits
    VLMPlanner -->|"PlannedAction JSON"| Limits
    MCPExt -->|"MCPServer (src/agent_project/mcp_server.py)"| Schema
    Limits --> Schema
    Schema --> Safety
    Safety --> Sandbox
    Sandbox -->|"sensitive only"| HITL
    RAGGraph -->|"draft answer"| CiteCheck

    subgraph ExecutionPlane["Controlled Execution & Audit Plane"]
        Tools["Shared Domain Tools (DRY)\nread_only | reversible_write | sensitive\n(src/agent_project/tools.py)"]
        Vault[("data/vaults/ or Temp Sandbox")]
        Trace[("JSONL Audit Traces\ntraces/ & evidence/\n(secret redaction enabled)")]
    end

    Sandbox -->|"read_only / reversible_write"| Tools
    HITL -->|"approved only"| Tools
    Tools <--> Vault
    Tools -->|"Structured ToolResult JSON"| Trace
    CiteCheck -->|"verified / flagged answer"| Trace
    Limits -->|"budget stop"| Trace
    Safety -->|"blocked obs"| Trace
    HITL -->|"confirmation_required / denied"| Trace

    Tools -->|"observation changes next plan"| AgentLoop
    Tools -->|"observation changes next plan"| VLMPlanner
```

## Key Trust Boundaries
1. **No direct model access to the filesystem:** Models only emit structured proposals; every path is checked with `Path.is_relative_to(base_dir)` and restricted to `.md`, `.markdown`, and `.txt`.
2. **Untrusted data cannot grant permissions:** Neither prompt-injected text inside slides nor model-supplied `confirmed=true` can bypass `extra="forbid"`, `indirect_injection_intent_guard`, or application-side human confirmation.
3. **DRY tool sharing:** `AgentRunner`, PySide6 Workbench v2, `vision_agent.py`, and `mcp_server.py` all invoke the exact same `execute_tool_structured()` policy gate.
4. **Grounded outputs & redaction:** `verify_citations()` validates every answer reference against `retrieved_sources`, and `tracing.py` redacts `api_key`, `authorization`, `openrouter_api_key`, and `token` fields before writing JSONL logs.
