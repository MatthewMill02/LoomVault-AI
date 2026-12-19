"""Moduł RAG dla LoomVault AI: chunking, lokalne embeddingi FastEmbed, indeks i weryfikacja cytowań."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agent_project.tools import ALLOWED_NOTE_EXTENSIONS, DEFAULT_VAULT_DIR

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CACHE_DIR = Path(".cache/fastembed")
DEFAULT_INDEX_DIR = Path(".cache/vault_index")

# Dopasowanie cytowań typu [source: Nazwa.md] lub [[Nazwa Notatki]]
_SOURCE_TAG_RE = re.compile(r"\[source:\s*([^\]]+?)\s*\]", re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    heading: str
    text: str


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float


class Embedder(Protocol):
    """Protokół pozwalający podmienić FastEmbed na deterministyczny mock w testach."""

    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    """Lokalny embedder oparty o bibliotekę FastEmbed z cache modelu w `.cache/`."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        cache_dir: Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = (cache_dir or DEFAULT_CACHE_DIR).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_model()
        vectors = list(model.embed(texts))
        return np.asarray(vectors, dtype=np.float32)


def chunk_markdown(
    source: str,
    content: str,
    max_chars: int = 700,
) -> list[DocumentChunk]:
    """Dzieli notatkę Markdown na fragmenty wg nagłówków ## z zachowaniem źródła."""
    if not content.strip():
        return []

    sections: list[tuple[str, list[str]]] = []
    current_heading = source.removesuffix(Path(source).suffix)
    current_lines: list[str] = []

    for line in content.splitlines():
        if line.startswith("# "):
            if current_lines and "".join(current_lines).strip():
                sections.append((current_heading, current_lines))
                current_lines = []
            current_heading = line[2:].strip()
            current_lines.append(line)
        elif line.startswith("## "):
            if current_lines and "".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            current_heading = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for heading, lines in sections:
        section_text = "\n".join(lines).strip()
        if not section_text:
            continue
        if len(section_text) <= max_chars:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source}::chunk_{chunk_idx}",
                    source=source,
                    heading=heading,
                    text=section_text,
                )
            )
            chunk_idx += 1
        else:
            paragraphs = re.split(r"\n\s*\n", section_text)
            buf = ""
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                if buf and len(buf) + len(para) + 2 > max_chars:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{source}::chunk_{chunk_idx}",
                            source=source,
                            heading=heading,
                            text=buf,
                        )
                    )
                    chunk_idx += 1
                    buf = para
                else:
                    buf = f"{buf}\n\n{para}" if buf else para
            if buf:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source}::chunk_{chunk_idx}",
                        source=source,
                        heading=heading,
                        text=buf,
                    )
                )
                chunk_idx += 1

    return chunks


def load_and_chunk_vault(
    vault_dir: Path | None = None,
    max_chars: int = 700,
) -> list[DocumentChunk]:
    """Wczytuje rekurencyjnie wszystkie notatki z katalogu vault i dzieli je na fragmenty."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    if not base_dir.exists():
        return []

    files: list[Path] = []
    for path in base_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(base_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.suffix.lower() in ALLOWED_NOTE_EXTENSIONS:
            files.append(path)

    all_chunks: list[DocumentChunk] = []
    for path in sorted(files, key=lambda p: p.relative_to(base_dir).as_posix().lower()):
        rel = path.relative_to(base_dir).as_posix()
        content = path.read_text(encoding="utf-8", errors="replace")
        all_chunks.extend(
            chunk_markdown(source=rel, content=content, max_chars=max_chars)
        )
    return all_chunks


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


class VaultIndex:
    """Reprodukowalny lokalny indeks wektorowy (cosine similarity) dla notatek vault."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        embedder: Embedder,
    ) -> None:
        self.chunks = chunks
        self.embeddings = _normalize_rows(embeddings.astype(np.float32))
        self.embedder = embedder

    @classmethod
    def build_from_vault(
        cls,
        vault_dir: Path | None = None,
        embedder: Embedder | None = None,
        max_chars: int = 700,
    ) -> "VaultIndex":
        active_embedder = embedder or FastEmbedder()
        chunks = load_and_chunk_vault(vault_dir=vault_dir, max_chars=max_chars)
        texts = [f"{c.source} | {c.heading}\n{c.text}" for c in chunks]
        embeddings = active_embedder.embed(texts)
        return cls(chunks=chunks, embeddings=embeddings, embedder=active_embedder)

    def save(self, index_dir: Path | None = None) -> Path:
        target = (index_dir or DEFAULT_INDEX_DIR).resolve()
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self.embeddings)
        meta = {
            "model_name": self.embedder.model_name,
            "chunk_count": len(self.chunks),
            "chunks": [asdict(c) for c in self.chunks],
        }
        (target / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(
        cls,
        index_dir: Path | None = None,
        embedder: Embedder | None = None,
    ) -> "VaultIndex":
        target = (index_dir or DEFAULT_INDEX_DIR).resolve()
        meta = json.loads((target / "chunks.json").read_text(encoding="utf-8"))
        embeddings = np.load(target / "embeddings.npy")
        chunks = [DocumentChunk(**item) for item in meta["chunks"]]
        active_embedder = embedder or FastEmbedder(model_name=meta["model_name"])
        return cls(chunks=chunks, embeddings=embeddings, embedder=active_embedder)

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        if not query.strip() or not self.chunks or self.embeddings.size == 0:
            return []
        q_vec = _normalize_rows(self.embedder.embed([query]))[0]
        scores = self.embeddings @ q_vec
        order = np.argsort(scores)[::-1][:top_k]
        return [
            SearchResult(chunk=self.chunks[int(idx)], score=float(scores[int(idx)]))
            for idx in order
        ]


def _normalize_source_name(name: str) -> str:
    cleaned = name.strip().lower().replace("\\", "/")
    cleaned = Path(cleaned).name
    if cleaned.endswith((".md", ".markdown", ".txt")):
        cleaned = Path(cleaned).stem
    return re.sub(r"[\s_\-]+", "", cleaned)


def _normalize_rel_source(name: str) -> str:
    cleaned = name.strip().lower().replace("\\", "/").lstrip("./")
    if cleaned.endswith((".md", ".markdown", ".txt")):
        p = Path(cleaned)
        cleaned = p.with_suffix("").as_posix()
    return re.sub(r"[\s_\-]+", "", cleaned)


def extract_citations(text: str) -> list[str]:
    """Wyciąga unikalne cytowania `[source: ...]` i `[[...]]` z odpowiedzi."""
    found: list[str] = []
    for match in _SOURCE_TAG_RE.findall(text):
        cleaned = match.strip()
        if cleaned and cleaned not in found:
            found.append(cleaned)
    for match in _WIKILINK_RE.findall(text):
        cleaned = match.strip()
        if cleaned and cleaned not in found:
            found.append(cleaned)
    return found


def verify_citations(text: str, retrieved_sources: set[str]) -> dict[str, Any]:
    """Deterministycznie sprawdza, czy każde cytowanie pochodzi z pobranych źródeł."""
    citations = extract_citations(text)
    allowed_names = {_normalize_source_name(src) for src in retrieved_sources}
    allowed_rels = {_normalize_rel_source(src) for src in retrieved_sources}

    valid: list[str] = []
    invalid: list[str] = []
    for cite in citations:
        if (
            _normalize_rel_source(cite) in allowed_rels
            or _normalize_source_name(cite) in allowed_names
        ):
            valid.append(cite)
        else:
            invalid.append(cite)

    return {
        "citations": citations,
        "valid": valid,
        "invalid": invalid,
        "all_valid": len(invalid) == 0,
    }
