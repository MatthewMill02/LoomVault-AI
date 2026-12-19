# LoomVault AI
by Mateusz Młyńczak

**LoomVault AI** is an autonomous desktop knowledge-base agent designed to organize, link, query, and synthesize notes across Obsidian-compatible Markdown vaults. It transforms unstructured incoming materials—raw text notes, lecture handouts, Word documents (with tables), PDFs, and slide snapshots—into a structured, searchable, and traceable knowledge repository.

---

## Project Brief

- **Project title:** LoomVault AI
- **Intended user:** Students, researchers, and knowledge workers maintaining connected note repositories (such as Obsidian vaults).
- **Problem and primary task:** Ingesting new learning materials requires tedious manual cross-referencing, filing, and formatting. LoomVault autonomously inspects the vault hierarchy (`<vaults_root>/<Base_Name>/<Note>.md`), creates new knowledge-base folders and Markdown notes, preserves tables and `[[wikilinks]]`, and answers questions with verified citations.
- **Why an agent is appropriate:** Updating a personal knowledge base is a multi-step decision process. The system must inspect existing folders and notes first, avoid overwriting or duplicating content, choose between creating a folder (`create_vault_folder`), creating a note (`create_vault_note`), or appending a section (`append_vault_section`), and operate inside strict trust boundaries.
- **Supported data:**
  - Multi-vault Obsidian-compatible directories (default `data/vaults/`, configurable in Settings).
  - Inbox queue (`data/inbox/`) for raw incoming files.
  - Attachments & tree display: `.md`, `.markdown`, `.txt`, `.docx` (headings, paragraphs, and **tables converted to Markdown** in document order), `.pdf` (`pypdf`), and images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`).
- **Safety boundaries & non-goals:**
  - Tool calls are sandboxed to the configured vault/inbox directories (`is_relative_to` check blocks path traversal and absolute paths).
  - Overwriting existing notes is prohibited (`already_exists`).
  - Deleting notes (`delete_vault_note`) requires an explicit application-side confirmation callback (CLI prompt / PySide6 dialog).

---

## Technological Decisions by Stage

Every major design choice across the five course milestones and the desktop workbench was driven by reliability, local-first privacy, cost control, and inspectability:

### Stage 1 — Bounded Agent Loop, Tracing & Multi-Provider LLM Layer
- **Bounded loop (`src/agent_project/agent.py`):** Capped at `max_steps=12` (adjustable in UI) with `temperature=0` to prevent runaway loops and keep tool calling deterministic.
- **Structured JSONL tracing (`src/agent_project/tracing.py`):** Every step logs `model`, `provider`, `finish_reason`, prompt/completion tokens, cost, latency, and tool observations to `traces/*.jsonl` so failures and tool design issues can be audited post-run.
- **Provider abstraction (`src/agent_project/llm.py`):** Unified `ModelClient` protocol supporting:
  - **Local GGUF (`LocalGGUFClient` via `llama-cpp-python`):** Default engine when a `.gguf` file exists in `models/` (runs offline with `$0` cost). Includes a custom `parse_gemma4_tool_calls()` parser to recover raw Gemma 4 `<|tool_call>...<tool_call|>` blocks.
  - **Google Gemini API (`GeminiClient`):** Uses Google's OpenAI-compatible endpoint with current `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` models (after Google deprecated `2.5-flash` for new keys). Preserves `extra_content.google.thought_signature` across multi-turn tool calls and sets `max_tokens=4096` so thinking tokens do not truncate visible replies.
  - **OpenRouter (`OpenRouterClient`):** Access to free and cloud models (e.g., `openrouter/free`, `google/gemma-4-26b-a4b-it`) with automatic provider-retry on broken replies.
  - **Local OpenAI-compatible server (`LocalOpenAIClient`):** Works with Ollama / LM Studio.
  - **`MockClient`:** Kept strictly for deterministic automated tests and predefined checkpoint demo buttons (removed from the user-selectable engine dropdown).
- **Secrets management:** API keys live only in gitignored `.env`; the UI never displays any fragment of a stored key.

### Stage 2 — Typed Tools, Trust Boundary & Local MCP Server
- **Single source of truth / DRY (`src/agent_project/tools.py`):** The agent loop, PySide6 UI, and MCP server all call the exact same `execute_tool_structured()` function.
- **9 typed tools validated with Pydantic (`ConfigDict(extra="forbid")`):**
  - `read_only` (5): `list_vault_notes`, `read_vault_note`, `search_vault_notes`, `list_inbox_notes`, `read_inbox_note`
  - `reversible_write` (3): `create_vault_folder` (knowledge base = folder), `create_vault_note` (note = `.md` file), `append_vault_section`
  - `sensitive` (1): `delete_vault_note` (blocks forged `confirmed=true` arguments and returns `confirmation_required` without a real app-side confirmation handler)
- **Clear folder vs. note separation:** Exposing `create_vault_folder` prevents the agent from creating a `.md` file when asked to create a knowledge base folder.
- **Local MCP Server (`src/agent_project/mcp_server.py`):** Exposes all 9 shared tools over **`stdio`** (no open network ports), supports `--vault-dir` / `--inbox-dir` CLI flags, and provides `build_mcp_client_config()` to generate ready-to-paste `mcpServers` JSON for external clients (Claude Desktop, Cursor, Antigravity).

### Stage 3 — Local Evidence-Grounded RAG (`FastEmbed` + `LangGraph`)
- **Local embeddings (`src/agent_project/rag.py`):** Uses **`BAAI/bge-small-en-v1.5`** via `FastEmbed` cached locally in `.cache/fastembed/`—fast, offline, and free.
- **Explicit state graph (`src/agent_project/rag_graph.py`):** Built with `LangGraph` (`retrieve -> evaluate_evidence -> generate_answer -> verify_citations`), enforcing a similarity threshold (`min_score=0.62`) that triggers safe **`Abstain`** when evidence is weak.
- **Hybrid + Offline Extractive mode:** When a cloud/local LLM is active, it synthesizes answers with `[source: ...]` citations; when no LLM is passed (`client=None`), RAG still operates **100% locally** via extractive quoting (0 tokens, `$0`, ~50–60 ms).
- **Evaluation:** Reproducible 10-question benchmark (`src/agent_project/eval_rag.py`, `evidence/etap3_eval_report.json`).

### Stage 4 — Multimodal VLM Loop & Safety Guards
- **Structured action planning (`src/agent_project/vision_agent.py`):** Every model turn is parsed into a strict Pydantic `PlannedAction` schema (`extra="forbid"`).
- **Deterministic safety interceptors:** `prompt_injection_guard`, `forged_confirmation_guard`, `indirect_injection_interceptor` (blocks `delete_vault_note` after detected injection), and `path_policy_guard`.
- **Hard execution caps:** Enforced `$0.10` USD cost limit and `12`-step limit in the VLM loop.
- **Hardware honesty:** Detects missing `*mmproj*.gguf` vision projectors on local GGUF models and warns the user immediately before running image analysis.
- **Evaluation:** Before-vs-After benchmark (`src/agent_project/eval_stage4.py`, `evidence/etap4_eval_report.json`).

### Stage 5 — Desktop Workbench v3 (PySide6), UX & Performance
- **Why PySide6 instead of a `localhost:port` web UI:**
  - Zero exposed HTTP ports (smaller attack surface for local vault access).
  - Native OS integration: drag & drop files from Windows Explorer, `Ctrl+V` clipboard image pasting, direct Obsidian folder management (right-click CRUD, double-click `NoteEditorDialog` / OS viewer), and `QProcess` lifecycle management for the `stdio` MCP server.
  - Clean separation: all agent, RAG, VLM, tool, and MCP logic is UI-agnostic and can be wrapped in a web API later without rewriting core code.
- **4-tab Workbench layout (`src/agent_project/ui/app.py`):**
  1. **`Czat i Agent`:** Left dynamic vault tree (`Inbox (surowe)` separated on top, live amber analysis / emerald final-source highlights, PPM **`Dodaj notatki...`** dialog), unified center chat with 4-mode router (`Agent`, `Tworzenie`, `RAG`, `VLM`), right live execution inspector + `AKTYWNY SILNIK` card (dynamically shows `FastEmbed` + LLM or `RAG OFFLINE` in RAG mode).
  2. **`Historia śladów`:** Visual rounded-card inspector and raw JSONL viewer for `traces/*.jsonl`.
  3. **`Serwer MCP` (`src/agent_project/ui/mcp_page.py`):** Start/stop `stdio` subprocess, live logs, 9-tool catalog, `Test MCP` self-audit, interactive tool tester, and copyable `mcpServers` JSON.
  4. **`Silnik i Ustawienia`:** Obsidian vault directory picker, unified model list with universal `+ Dodaj nowy model...` dialog (no API key fragments displayed), and `max_steps` control.
- **Consistent visual system:** Custom neutral dark theme (`theme.py`), local Lucide SVG icons (`ui/icons/`), and real rounded `QFrame` cards (`ChatViewWidget`) across chat, live inspector, and trace history.
- **Rich document parsing (`src/agent_project/file_extract.py`):** Walks DOCX XML body order (`CT_P` + `CT_Tbl`) to preserve headings and convert **Word tables into valid Markdown tables**; extracts PDF text via `pypdf`; truncates safely at `12 000` chars per attachment.
- **Responsive live composer (`src/agent_project/ui/autocomplete.py`):** Single-line `QTextEdit` with Notepad++-style autocomplete and `VaultRefHighlighter` (`QSyntaxHighlighter`) that highlights existing vault folders (bold violet) and files (bold blue) live while typing. Cached with a 4 s TTL and zero disk I/O per keystroke (~`0.66 ms` avg, `<5 ms` max).
- **Console-free launch & ~4.8× faster startup:**
  - `run_gui.bat` launches `.venv\Scripts\pythonw.exe` detached with `sys.stdout`/`sys.stderr` guarded to `os.devnull`, leaving only the single GUI window.
  - Lazy imports for `openai` (`llm.py`), `langgraph` (`rag_graph.py`), and `mcp.server` (`mcp_server.py`) reduced measured startup time from **`3,570 ms` → `738 ms`**.

---

## Final Submission Deliverables

- **Final Report (≤ 2 pages):** [docs/final_report.md](docs/final_report.md)
- **Unified Architecture & Trust-Boundary Diagram:** [docs/architecture_and_trust_boundary.md](docs/architecture_and_trust_boundary.md)
- **Deliverables Index (Meetings 1–5):** [docs/deliverables_index.md](docs/deliverables_index.md)
- **Release Recommendation:** `CONDITIONAL_GO_PILOT` (metrics in `evidence/etap3_eval_report.json` and `evidence/etap4_eval_report.json`)

Architecture diagrams:
- [docs/etap2_tool_control_diagram.md](docs/etap2_tool_control_diagram.md)
- [docs/etap3_rag_graph_diagram.md](docs/etap3_rag_graph_diagram.md)
- [docs/etap4_safe_vision_diagram.md](docs/etap4_safe_vision_diagram.md)

---

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
git clone <repository-url>
cd LoomVault-ai
uv sync --locked
cp .env.example .env
```

Optional API keys inside `.env` (never committed):

```env
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_key_here
MODEL_NAME=google/gemma-4-26b-a4b-it
OPENROUTER_API_KEY=your_openrouter_key_here
```

### Running the Application

#### 1. Desktop GUI (PySide6)
Double-click `run_gui.bat` (launches cleanly via `pythonw.exe` with no background console), or run:

```bash
uv run --no-sync python -m agent_project.main --ui
```

#### 2. Predefined Checkpoint Scenarios & Evaluations (CLI)

```bash
# Stage 1: success & controlled failure (step limit)
uv run --no-sync python -m agent_project.main --scenario success
uv run --no-sync python -m agent_project.main --scenario failure

# Stage 2: multi-tool adaptation (already_exists -> append) & blocked sensitive action
uv run --no-sync python -m agent_project.main --scenario tools-adapt
uv run --no-sync python -m agent_project.main --scenario sensitive-blocked

# Stage 3: FastEmbed + LangGraph RAG (citations, abstention, and 10-question eval)
uv run --no-sync python -m agent_project.main --scenario rag-cited
uv run --no-sync python -m agent_project.main --scenario rag-abstain
uv run --no-sync python -m agent_project.main --eval-stage3

# Stage 4: Multimodal VLM loop, Pydantic planning, safety guards & Before-vs-After eval
uv run --no-sync python -m agent_project.main --eval-stage4
```

#### 3. Local MCP Server (`stdio`)

```bash
uv run --no-sync python -m agent_project.mcp_server --vault-dir data/vaults --inbox-dir data/inbox
```

### Running Tests & Linting

All automated tests run against mock clients (zero external API usage):

```bash
uv run --no-sync pytest
uv run --no-sync ruff check .
```
