# LoomVault AI

LoomVault AI is a local-first desktop agent for building and maintaining Obsidian-compatible Markdown knowledge bases. It converts source documents into structured `.md` notes, organizes them inside dedicated vault folders, answers questions with verified citations, and tracks every reversible change with Undo/Diff history.

## What It Does

- **Base-first workflow:** The main screen displays all knowledge bases (subfolders inside your vaults directory) as cards, alongside a **`+ Nowa baza`** button. Clicking any base opens its actions: add information, extract information (scoped RAG), analyze, summarize, and delete notes, plus direct access to files in the built-in Markdown editor.
- **Guided 2-step wizard:** Creating a base or running an action opens a clean two-step dialog:
  1. Drop or pick files from disk (or skip files when optional).
  2. Add optional instructions or a question, then press `Enter` to run immediately (`Shift+Enter` for a new line).
- **Live process stream and separate diagnostics:** Execution progress, results, and optional follow-up chat stay in the right-hand panel on the main screen. Detailed step traces, KPI counters (steps, tokens, cost, latency), SQLite cache management, and saved JSONL trace history live in the dedicated **`Analiza i cache`** tab.
- **Document conversion to Markdown (no 12k truncation):** Converts `.txt`, `.md`, `.markdown`, `.docx` (headings, lists, paragraphs, and tables in XML order), `.pdf` (page-by-page), `.csv` (auto-detected delimiter to Markdown table), `.xlsx` (per-sheet Markdown tables), and `.pptx` (titles, bullet levels, tables, and speaker notes) with YAML frontmatter. When no LLM is configured (`Mock` mode), adding files still works locally via deterministic Markdown conversion.
- **Multimodal vision support (VLM):** Images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, or `Ctrl+V` clipboard paste) are processed through a structured Pydantic action loop with deterministic safety guards.

## How It Works

1. **Deterministic tool and trust layer (`tools.py`):** All 15 domain tools are validated with Pydantic (`ConfigDict(extra="forbid")`), restricted to configured vault/inbox directories via `Path.is_relative_to()`, and grouped into three tiers:
   - `read_only`: `list_vault_notes`, `read_vault_note`, `search_vault_notes`, `analyze_vault_links`, `list_vault_history`, `list_inbox_notes`, `read_inbox_note`
   - `reversible_write`: `create_vault_folder`, `create_vault_note`, `append_vault_section`, `update_vault_section`, `move_vault_note`, `convert_inbox_to_note`, `undo_last_vault_change`
   - `sensitive`: `delete_vault_note` (always requires explicit app-side user confirmation)
2. **Undo and link auditing (`vault_history.py`):** Every write, edit, move, or delete records a snapshot and unified diff inside `<vault_dir>/.loomvault_history/` (ignored by tools and indexing). Broken `[[wikilinks]]`, orphan notes, untagged files, and duplicate filenames can be audited at any time.
3. **Bounded multi-turn agent (`agent.py`, `router.py`):** The agent loop runs up to 12 steps and `$0.10` per run, preserves conversation context across turns inside a session, logs redacted JSONL traces (`tracing.py`), and uses a deterministic router to dispatch between tool execution, RAG, and VLM.
4. **Hybrid multilingual RAG (`rag.py`, `rag_graph.py`):** Markdown notes are split by headings with YAML/inline tag metadata and indexed incrementally in SQLite (`.cache/vault_index/index.sqlite3` using `mtime` and `sha256` so only added/modified files are re-embedded). Retrieval combines multilingual cosine similarity with BM25 and supports base/tag filtering. A `LangGraph` workflow handles query rewriting, vault listing, citation verification (`[source: ...]`, `[[...]]`), clarifying prompts, and safe abstention when evidence is weak.
5. **Safety guards for vision (`vision_agent.py`):** Every VLM turn is validated against the strict `PlannedAction` schema and inspected for forged confirmation flags, prompt-injection patterns, unauthorized delete intents, and disallowed paths.
6. **Local MCP server (`mcp_server.py`):** Dynamically registers all tools from `TOOL_SPECS` over `stdio` (no open network ports), managed directly from the **`Serwer MCP`** tab or by external MCP clients.
7. **Multi-provider LLM layer (`llm.py`):** Unified `ModelClient` interface supporting Google Gemini (OpenAI-compatible endpoint), OpenRouter, local OpenAI-compatible servers (Ollama, LM Studio), and optional local `.gguf` files via `llama-cpp-python` (with a fallback parser for raw Gemma 4 tool-call tokens). API keys stay strictly in `.env`.

## Technologies Used

- **Runtime & Packaging:** Python `>=3.12,<3.15`, `uv`
- **Desktop UI:** PySide6
- **Agent & RAG:** LangGraph, FastEmbed (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), NumPy, SQLite
- **Validation & Integration:** Pydantic v2, MCP (`stdio`), `python-dotenv`
- **LLM Clients:** OpenAI SDK (Gemini, OpenRouter, Ollama / LM Studio), optional `llama-cpp-python`
- **Document Conversion:** `python-docx`, `pypdf`, `openpyxl`, `python-pptx`, stdlib `csv`
- **Quality & Testing:** `pytest`, `ruff`

## Getting Started

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)

### Installation

```bash
uv sync
cp .env.example .env
```

Add optional API keys inside `.env` (never committed to git):

```env
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_key_here
MODEL_NAME=google/gemma-4-26b-a4b-it
OPENROUTER_API_KEY=your_openrouter_key_here
```

On first RAG search, FastEmbed downloads `paraphrase-multilingual-MiniLM-L12-v2` (~220 MB) once into `.cache/fastembed/`.

### Running the Desktop App

On Windows, double-click `run_gui.bat` (starts detached via `pythonw.exe` without a background console), or run:

```bash
uv run --no-sync python -m agent_project.main --ui
```

### Running the Local MCP Server (`stdio`)

```bash
uv run --no-sync python -m agent_project.mcp_server --vault-dir data/vaults --inbox-dir data/inbox
```

### Running a CLI Goal

```bash
uv run --no-sync python -m agent_project.main --goal "Summarize the notes in Podstawy_AI" --live
```

### Running Tests and Linting

```bash
uv run --no-sync pytest
uv run --no-sync ruff check .
```
