# LoomVault AI

**LoomVault AI** is an autonomous knowledge base agent designed to organize, link, query, and synthesize notes across personal knowledge management systems (such as Obsidian-compatible Markdown vaults). It transforms unstructured incoming materials—ranging from raw notes and lecture summaries to documents and diagram snapshots—into an interconnected, searchable knowledge graph.

---

## Project Brief

- **Project title:** LoomVault AI
- **Intended user:** Students, researchers, and knowledge workers maintaining connected note repositories (such as Obsidian vaults).
- **Problem and primary task:** Ingesting new learning materials (notes, handouts, and document excerpts) requires tedious manual cross-referencing, linking, and filing. LoomVault autonomously inspects the current vault structure, identifies relevant related topics, suggests cross-references (`[[wikilinks]]`), appends or creates organized Markdown notes, and generates multi-source topic syntheses on demand.
- **Why an agent is appropriate:** Processing new information against an existing knowledge repository is not a single-shot task. The system must observe the vault structure first, determine whether a topic already exists, inspect note contents to avoid redundancy, and iteratively choose whether to update existing records or create new ones with contextual backlinks.
- **Planned data:**
  - Mock and user Obsidian vaults containing Markdown (`.md`) files with headers, tags, and `[[wikilinks]]`.
  - Inbox queues containing raw incoming inputs (`.txt`, `.md`, `.pdf`, `.docx`).
- **Planned tools:**
  - `list_vault_notes`: Inspect the vault file tree or folder contents.
  - `read_vault_note`: Read specific note contents and section headers.
  - `search_vault_keywords`: Locate relevant notes matching terms or topics.
  - `write_or_append_note`: Create new notes or append enriched sections with backlinks.
- **Planned visual input:**
  - Screenshots of lecture slides, diagrams, and tabular data (`.png`, `.jpg`) to be transcribed and converted into Markdown tables or Mermaid diagrams.
- **Success criteria:**
  - Accurately identifies whether new material belongs to an existing note or warrants a new file.
  - Produces valid, human-readable Markdown with contextually accurate `[[wikilinks]]`.
  - Answers user topic queries with citations pointing to specific files and headings.
  - Operates within bounded execution step limits and outputs reproducible JSONL execution traces.
- **Non-goals and safety boundaries:**
  - **Non-goals:** The agent will not act as a full file system manager, sync engine, or real-time note editor inside GUI clients.
  - **Safety boundaries:** Tool calls are constrained strictly to the designated vault workspace directory (sandbox boundary). Destructive file overwrites and global file deletions are strictly prohibited.

---

## Key Highlights

- **Context-Aware Linking:** Preserves bidirectional linkages using standard `[[wikilink]]` syntax to integrate smoothly into personal knowledge networks.
- **Deduplication by Inspection:** Checks existing notes before writing, avoiding redundant duplicate files.
- **Synthesis & Retrieval:** Capable of scanning topical subfolders to generate comprehensive study guides and targeted summaries.
- **Traceable Execution:** Every reasoning step, tool observation, token footprint, and execution delay is tracked in structured JSONL traces.

---

## Roadmap

- [x] Core agent loop with bounded execution steps (max 12) and full JSONL tracing (`model`, `provider`, tokens, cost, latency).
- [x] Read-only vault inspection tools (`list_vault_notes`, `read_vault_note`, `search_vault_notes`) with `is_relative_to` path sandboxing.
- [x] Reversible write tools (`create_vault_note`, `append_vault_section`) with state checks (`already_exists`, `not_found`).
- [x] Sensitive tool (`delete_vault_note`) gated by real application-side confirmation (CLI prompt / PySide6 dialog).
- [x] Local Model Context Protocol (MCP) server (`src/agent_project/mcp_server.py`) reusing the shared tool layer.
- [x] Interactive PySide6 Workbench v2 UI with provider selection (Mock, OpenRouter, local `.gguf`, Ollama / LM Studio) and trace history browser.
- [x] Evidence-grounded RAG (`src/agent_project/rag.py`, `FastEmbed` cached in `.cache/fastembed`), `LangGraph` state graph (`src/agent_project/rag_graph.py`), citation verification, and 10-question evaluation (`src/agent_project/eval_rag.py`).
- [x] Multimodal control loop (`src/agent_project/vision_agent.py`), Pydantic `PlannedAction` validation, hard `$0.10` / `12`-step limits, prompt-injection guards, Before-vs-After evaluation (`src/agent_project/eval_stage4.py`), and fixed cases (`data/eval/etap4_cases.json`).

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

Set your configuration and model keys inside `.env`:

```env
MODEL_NAME=google/gemma-4-26b-a4b-it
OPENROUTER_API_KEY=your_api_key_here
```

### Running the Workbench (GUI & CLI)

#### 1. Interactive Desktop GUI (PySide6)
Launch the graphical workbench to test the agent, browse notes, monitor reasoning steps and trace logs in real-time:

```bash
uv run python -m agent_project.main --ui
```

#### 2. Running Predefined Checkpoint Scenarios (CLI)
Run deterministic course validation runs (representative traces saved in `evidence/`):

```bash
# Stage 1: success & controlled failure (step limit)
uv run --no-sync python -m agent_project.main --scenario success
uv run --no-sync python -m agent_project.main --scenario failure

# Stage 2: multi-tool adaptation (already_exists -> append) & blocked sensitive action
uv run --no-sync python -m agent_project.main --scenario tools-adapt
uv run --no-sync python -m agent_project.main --scenario sensitive-blocked

# Stage 3: FastEmbed + LangGraph RAG (verified citations, abstention, and 10-question eval)
uv run --no-sync python -m agent_project.main --scenario rag-cited
uv run --no-sync python -m agent_project.main --scenario rag-abstain
uv run --no-sync python -m agent_project.main --eval-stage3

# Stage 4: Multimodal VLM loop, Pydantic planning, safety guards & Before-vs-After eval
uv run --no-sync python -m agent_project.main --eval-stage4

# Live run with OpenRouter (model selectable via --model)
uv run --no-sync python -m agent_project.main --live --model openrouter/free --goal "List vault notes"
```

#### 3. Running the Local MCP Server
Expose the shared vault tools over Model Context Protocol (`stdio`):

```bash
uv run --no-sync python -m agent_project.mcp_server
```

Architecture diagrams:
- [docs/etap2_tool_control_diagram.md](docs/etap2_tool_control_diagram.md)
- [docs/etap3_rag_graph_diagram.md](docs/etap3_rag_graph_diagram.md)
- [docs/etap4_safe_vision_diagram.md](docs/etap4_safe_vision_diagram.md)

### Running Tests & Linting

Automated tests run against mock clients to ensure zero external API usage during test runs:

```bash
uv run --no-sync pytest
uv run --no-sync ruff check .
```