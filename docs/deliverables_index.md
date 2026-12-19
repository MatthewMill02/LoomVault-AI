# LoomVault AI — Course Deliverables Index (Meetings 1–5)

This index maps every course meeting's required deliverables to exact files, tests, traces, commits, and reproducible commands in this repository.

## Git Checkpoints
- **Stage 1 & 2:** commit `65f1fb3` — `feat: complete Stage 1 & 2 (agent loop, typed tools, MCP server, PySide6 Workbench v2)`
- **Stage 3:** commit `6cf9443` — `feat: complete Stage 3 (FastEmbed RAG, LangGraph state graph, citation verification, 10-question eval)`
- **Stage 4:** commit `7cf92ce` — `feat: complete Stage 4 (VLM loop, Pydantic planning, cost cap, prompt-injection guards, Before/After eval)`

---

## Deliverables by Meeting

| Meeting | Focus | Implementation | Diagrams / Docs | Tests & Fixed Cases | Evidence Traces / Reports | Run Command |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Meeting 1** | Bounded Agent Loop & Tracing | `src/agent_project/agent.py`, `src/agent_project/llm.py`, `src/agent_project/tracing.py`, `src/agent_project/main.py`, `data/vaults/`, `data/inbox/` | `README.md` | `tests/test_setup.py`, `tests/test_agent.py` | `evidence/etap1_success.jsonl`, `evidence/etap1_failure.jsonl` | `uv run --no-sync python -m agent_project.main --scenario success` / `--scenario failure` |
| **Meeting 2** | Typed Tools, Permissions & MCP Server | `src/agent_project/tools.py`, `src/agent_project/mcp_server.py`, `src/agent_project/ui/` (PySide6 Workbench v2 + HITL dialog) | `docs/etap2_tool_control_diagram.md` | `tests/test_tools_and_mcp.py` | `evidence/etap2_tools_adapt.jsonl`, `evidence/etap2_sensitive_blocked.jsonl` | `uv run --no-sync python -m agent_project.main --scenario tools-adapt` / `--scenario sensitive-blocked` / `python -m agent_project.mcp_server` |
| **Meeting 3** | State, Memory, RAG (`FastEmbed`) & `LangGraph` | `src/agent_project/rag.py`, `src/agent_project/rag_graph.py`, `src/agent_project/eval_rag.py` | `docs/etap3_rag_graph_diagram.md` | `tests/test_rag_graph.py`, `data/eval/etap3_questions.json` | `evidence/etap3_cited_answer.jsonl`, `evidence/etap3_abstention.jsonl`, `evidence/etap3_eval_report.json` | `uv run --no-sync python -m agent_project.main --scenario rag-cited` / `--scenario rag-abstain` / `--eval-stage3` |
| **Meeting 4** | Vision (VLM), Pydantic Planning, Safety & Eval | `src/agent_project/vision_agent.py`, `src/agent_project/eval_stage4.py`, `data/images/*.png` | `docs/etap4_safe_vision_diagram.md` | `tests/test_stage4_vision_safety.py`, `data/eval/etap4_cases.json` | `evidence/etap4_vision_decision.jsonl`, `evidence/etap4_injection_blocked.jsonl`, `evidence/etap4_eval_report.json` | `uv run --no-sync python -m agent_project.main --eval-stage4` |
| **Meeting 5** | Final Presentation, Defense & Release Decision | Full repository + `run_gui.bat` | `docs/final_report.md`, `docs/architecture_and_trust_boundary.md`, `docs/deliverables_index.md` | Full suite: `uv run --no-sync pytest` (`34` tests) & `uv run --no-sync ruff check .` | All `evidence/` artifacts listed above | `run_gui.bat` or `uv run --no-sync python -m agent_project.main --ui` |

## Secrets & Large Files Hygiene
The following paths are intentionally excluded by `.gitignore` and never committed:
- `.env` (private OpenRouter API key)
- `models/*.gguf` (multi-GB local model weights; only `models/.gitkeep` is tracked)
- `.cache/` (`FastEmbed` ~67 MB local cache and vector index)
- `traces/*.jsonl` (ad-hoc local runs; curated evidence lives in `evidence/`)
