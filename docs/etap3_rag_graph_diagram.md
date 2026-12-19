# Stage 3 Architecture: Evidence-Grounded RAG & LangGraph State Graph

This diagram shows the explicit `LangGraph` workflow implemented in `src/agent_project/rag_graph.py`, combining local `FastEmbed` retrieval (`.cache/fastembed`), bounded query rewriting, vault tool integration, deterministic citation verification, and safe abstention.

```mermaid
flowchart TD
    Start(["User Question"]) --> Retrieve["retrieve\n(FastEmbed + numpy cosine similarity)"]
    Retrieve --> Eval{"evaluate_evidence"}

    Eval -->|"Sufficient evidence"| Answer["generate_answer\n(grounded in retrieved chunks only)"]
    Eval -->|"Insufficient & attempts < max"| Rewrite["rewrite_query\n(focus terms)"]
    Eval -->|"List/files intent"| Tool["run_vault_tool\n(list_vault_notes)"]
    Eval -->|"Ambiguous intent"| Ask["ask_user\n(clarify topic)"]
    Eval -->|"Insufficient & max attempts reached"| Abstain["abstain\n(name missing evidence)"]

    Rewrite --> Retrieve
    Tool --> Eval
    Answer --> Verify["verify_citations\n(deterministic check vs retrieved_sources)"]
    Verify --> EndNode(["END — Verified Answer"])
    Ask --> EndNode2(["END — Clarification Request"])
    Abstain --> EndNode3(["END — Safe Abstention"])
```

## Five Allowed Graph Decisions
| Decision | Trigger | Outcome |
| :--- | :--- | :--- |
| `answer` | Retrieved evidence meets threshold (or tool returned file list) | Generates answer and runs `verify_citations` |
| `search_again` | First retrieval below threshold and `search_attempts < max_search_attempts` | Rewrites query and retries bounded retrieval |
| `use_tool` | User asks to list/inspect vault files | Calls shared `list_vault_notes()` and re-evaluates |
| `ask_user` | Intent is ambiguous / underspecified | Requests clarification instead of guessing |
| `abstain` | Evidence still insufficient after bounded search | Explicitly refuses to answer and names missing evidence |
