"""Moduł hybrydowego RAG dla LoomVault AI.

Funkcje:
- chunking Markdown po nagłówkach z ekstrakcją tagów YAML/inline i nazwy bazy (podfolderu),
- wielojęzyczne embeddingi lokalne FastEmbed (`paraphrase-multilingual-MiniLM-L12-v2`, 220 MB),
- przyrostowy indeks SQLite (hash/mtime — przeliczane są wyłącznie zmienione pliki),
- wyszukiwanie hybrydowe (cosine + BM25) z filtrowaniem po bazie i tagach,
- deterministyczna weryfikacja cytowań `[source: ...]` i `[[...]]`.
"""

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from agent_project.tools import (
    ALLOWED_NOTE_EXTENSIONS,
    DEFAULT_VAULT_DIR,
    parse_note_tags,
)

DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CACHE_DIR = Path(".cache/fastembed")
DEFAULT_INDEX_DIR = Path(".cache/vault_index")
INDEX_DB_NAME = "index.sqlite3"

_SOURCE_TAG_RE = re.compile(r"\[source:\s*([^\]]+?)\s*\]", re.IGNORECASE)
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:[|#][^\]]*)?\]\]")
_TOKEN_RE = re.compile(r"[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ0-9_]{2,}")

_STOPWORDS = {
    "jak",
    "jaki",
    "jaka",
    "jakie",
    "czy",
    "gdzie",
    "kiedy",
    "jest",
    "są",
    "się",
    "co",
    "kto",
    "nie",
    "tak",
    "dla",
    "oraz",
    "lub",
    "albo",
    "przy",
    "przez",
    "the",
    "and",
    "for",
    "are",
    "with",
    "what",
    "how",
    "where",
    "when",
}


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    source: str
    heading: str
    text: str
    base_folder: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0


class Embedder(Protocol):
    """Protokół pozwalający podmienić FastEmbed na deterministyczny mock w testach."""

    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    """Lokalny wielojęzyczny embedder FastEmbed z cache w `.cache/fastembed/`."""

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

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_model()
        if hasattr(model, "query_embed"):
            vectors = list(model.query_embed(queries))
            return np.asarray(vectors, dtype=np.float32)
        return self.embed(queries)


def _tokenize_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        # Proste ujednolicenie fleksyjne PL/EN dla dłuższych słów
        stem = raw[:5] if len(raw) > 5 and raw.isalpha() else raw
        tokens.append(stem)
    return tokens


def _base_from_source(source: str) -> str:
    parts = Path(source.replace("\\", "/")).parts
    return parts[0] if len(parts) > 1 else ""


def chunk_markdown(
    source: str,
    content: str,
    max_chars: int = 700,
) -> list[DocumentChunk]:
    """Dzieli notatkę Markdown na fragmenty wg nagłówków z metadanymi bazy i tagów."""
    if not content.strip():
        return []

    tags = tuple(parse_note_tags(content))
    base_folder = _base_from_source(source)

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
                    base_folder=base_folder,
                    tags=tags,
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
                            base_folder=base_folder,
                            tags=tags,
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
                        base_folder=base_folder,
                        tags=tags,
                    )
                )
                chunk_idx += 1

    return chunks


def _iter_vault_files(vault_dir: Path) -> list[Path]:
    if not vault_dir.exists():
        return []
    files: list[Path] = []
    for path in vault_dir.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(vault_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.suffix.lower() in ALLOWED_NOTE_EXTENSIONS:
            files.append(path)
    return sorted(files, key=lambda p: p.relative_to(vault_dir).as_posix().lower())


def load_and_chunk_vault(
    vault_dir: Path | None = None,
    max_chars: int = 700,
) -> list[DocumentChunk]:
    """Wczytuje rekurencyjnie wszystkie notatki z katalogu vault i dzieli je na fragmenty."""
    base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
    all_chunks: list[DocumentChunk] = []
    for path in _iter_vault_files(base_dir):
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


def _init_sqlite(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS files ("
        "source TEXT PRIMARY KEY, mtime REAL NOT NULL, sha256 TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS chunks ("
        "chunk_id TEXT PRIMARY KEY, source TEXT NOT NULL, base_folder TEXT NOT NULL, "
        "heading TEXT NOT NULL, text TEXT NOT NULL, tags_json TEXT NOT NULL, "
        "embedding BLOB NOT NULL)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    conn.commit()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bm25_scores(
    query: str,
    doc_tokens: list[list[str]],
    doc_freqs: dict[str, int],
    avg_dl: float,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    n_docs = len(doc_tokens)
    scores = np.zeros(n_docs, dtype=np.float32)
    q_terms = _tokenize_bm25(query)
    if not q_terms or n_docs == 0 or avg_dl <= 0:
        return scores

    for idx, tokens in enumerate(doc_tokens):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        total = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avg_dl)
            total += idf * (freq * (k1 + 1.0)) / denom
        scores[idx] = total
    return scores


class VaultIndex:
    """Lokalny indeks hybrydowy (dense cosine + BM25) z przyrostowym zapisem SQLite."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embeddings: np.ndarray,
        embedder: Embedder,
    ) -> None:
        self.chunks = chunks
        self.embeddings = (
            _normalize_rows(embeddings.astype(np.float32))
            if embeddings.size
            else np.zeros((0, 0), dtype=np.float32)
        )
        self.embedder = embedder
        self._doc_tokens: list[list[str]] = [
            _tokenize_bm25(f"{c.source} {c.heading} {c.text} {' '.join(c.tags)}")
            for c in chunks
        ]
        self._doc_freqs: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for tok in set(tokens):
                self._doc_freqs[tok] = self._doc_freqs.get(tok, 0) + 1
        self._avg_dl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 0.0
        )

    def list_bases(self) -> list[str]:
        return sorted({c.base_folder for c in self.chunks if c.base_folder})

    def list_tags(self) -> list[str]:
        tags: set[str] = set()
        for c in self.chunks:
            tags.update(c.tags)
        return sorted(tags)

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

    @classmethod
    def build_or_update(
        cls,
        vault_dir: Path | None = None,
        index_dir: Path | None = None,
        embedder: Embedder | None = None,
        max_chars: int = 700,
    ) -> tuple["VaultIndex", dict[str, int]]:
        """Buduje lub przyrostowo aktualizuje indeks SQLite (re-embed tylko zmienionych plików)."""
        base_dir = (vault_dir or DEFAULT_VAULT_DIR).resolve()
        target_dir = (index_dir or DEFAULT_INDEX_DIR).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        db_path = target_dir / INDEX_DB_NAME
        active_embedder = embedder or FastEmbedder()

        stats = {"added": 0, "updated": 0, "deleted": 0, "unchanged": 0}
        with sqlite3.connect(str(db_path)) as conn:
            _init_sqlite(conn)
            meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if (
                meta_rows.get("model_name") != active_embedder.model_name
                or meta_rows.get("max_chars") != str(max_chars)
            ):
                conn.execute("DELETE FROM chunks")
                conn.execute("DELETE FROM files")
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES('model_name', ?)",
                    (active_embedder.model_name,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES('max_chars', ?)",
                    (str(max_chars),),
                )
                conn.commit()

            stored_files: dict[str, tuple[float, str]] = {
                row[0]: (float(row[1]), str(row[2]))
                for row in conn.execute("SELECT source, mtime, sha256 FROM files").fetchall()
            }

            current_files = _iter_vault_files(base_dir)
            current_map = {
                p.relative_to(base_dir).as_posix(): p for p in current_files
            }

            # 1. Usuń pliki, których już nie ma na dysku
            for removed_source in set(stored_files) - set(current_map):
                conn.execute("DELETE FROM chunks WHERE source = ?", (removed_source,))
                conn.execute("DELETE FROM files WHERE source = ?", (removed_source,))
                stats["deleted"] += 1

            # 2. Wykryj nowe i zmodyfikowane pliki
            to_embed_meta: list[tuple[str, float, str, list[DocumentChunk]]] = []
            for source, path in current_map.items():
                mtime = path.stat().st_mtime
                prev = stored_files.get(source)
                if prev is not None and abs(prev[0] - mtime) < 1e-6:
                    stats["unchanged"] += 1
                    continue
                digest = _sha256_file(path)
                if prev is not None and prev[1] == digest:
                    conn.execute(
                        "UPDATE files SET mtime = ? WHERE source = ?", (mtime, source)
                    )
                    stats["unchanged"] += 1
                    continue
                content = path.read_text(encoding="utf-8", errors="replace")
                file_chunks = chunk_markdown(
                    source=source, content=content, max_chars=max_chars
                )
                if prev is None:
                    stats["added"] += 1
                else:
                    stats["updated"] += 1
                to_embed_meta.append((source, mtime, digest, file_chunks))

            # 3. Przelicz embeddingi wyłącznie dla nowych/zmodyfikowanych fragmentów
            all_new_texts: list[str] = []
            slices: list[tuple[str, float, str, list[DocumentChunk], int, int]] = []
            cursor = 0
            for source, mtime, digest, file_chunks in to_embed_meta:
                start = cursor
                for ch in file_chunks:
                    all_new_texts.append(f"{ch.source} | {ch.heading}\n{ch.text}")
                cursor += len(file_chunks)
                slices.append((source, mtime, digest, file_chunks, start, cursor))

            new_embs = (
                active_embedder.embed(all_new_texts)
                if all_new_texts
                else np.zeros((0, 0), dtype=np.float32)
            )
            if new_embs.size:
                new_embs = _normalize_rows(new_embs.astype(np.float32))

            for source, mtime, digest, file_chunks, start, _end in slices:
                conn.execute("DELETE FROM chunks WHERE source = ?", (source,))
                conn.execute(
                    "INSERT OR REPLACE INTO files(source, mtime, sha256) VALUES(?, ?, ?)",
                    (source, mtime, digest),
                )
                for local_idx, ch in enumerate(file_chunks):
                    vec = new_embs[start + local_idx].astype(np.float32).tobytes()
                    conn.execute(
                        "INSERT INTO chunks(chunk_id, source, base_folder, heading, text, tags_json, embedding) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?)",
                        (
                            ch.chunk_id,
                            ch.source,
                            ch.base_folder,
                            ch.heading,
                            ch.text,
                            json.dumps(list(ch.tags), ensure_ascii=False),
                            vec,
                        ),
                    )
            conn.commit()

            # 4. Odczytaj spójny stan z SQLite
            rows = conn.execute(
                "SELECT chunk_id, source, base_folder, heading, text, tags_json, embedding "
                "FROM chunks ORDER BY source ASC, chunk_id ASC"
            ).fetchall()

        chunks: list[DocumentChunk] = []
        vectors: list[np.ndarray] = []
        for chunk_id, source, base_folder, heading, text, tags_json, emb_blob in rows:
            tags_list = json.loads(tags_json) if tags_json else []
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    source=source,
                    heading=heading,
                    text=text,
                    base_folder=base_folder,
                    tags=tuple(tags_list),
                )
            )
            vectors.append(np.frombuffer(emb_blob, dtype=np.float32))

        matrix = (
            np.vstack(vectors).astype(np.float32)
            if vectors
            else np.zeros((0, 0), dtype=np.float32)
        )
        return cls(chunks=chunks, embeddings=matrix, embedder=active_embedder), stats

    def save(self, index_dir: Path | None = None) -> Path:
        """Zapisuje indeks do SQLite oraz legacy `chunks.json`/`embeddings.npy`."""
        target = (index_dir or DEFAULT_INDEX_DIR).resolve()
        target.mkdir(parents=True, exist_ok=True)
        np.save(target / "embeddings.npy", self.embeddings)
        meta = {
            "model_name": self.embedder.model_name,
            "chunk_count": len(self.chunks),
            "chunks": [
                {
                    **asdict(c),
                    "tags": list(c.tags),
                }
                for c in self.chunks
            ],
        }
        (target / "chunks.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        db_path = target / INDEX_DB_NAME
        with sqlite3.connect(str(db_path)) as conn:
            _init_sqlite(conn)
            conn.execute("DELETE FROM chunks")
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES('model_name', ?)",
                (self.embedder.model_name,),
            )
            for idx, ch in enumerate(self.chunks):
                vec = (
                    self.embeddings[idx].astype(np.float32).tobytes()
                    if self.embeddings.size
                    else b""
                )
                conn.execute(
                    "INSERT INTO chunks(chunk_id, source, base_folder, heading, text, tags_json, embedding) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?)",
                    (
                        ch.chunk_id,
                        ch.source,
                        ch.base_folder,
                        ch.heading,
                        ch.text,
                        json.dumps(list(ch.tags), ensure_ascii=False),
                        vec,
                    ),
                )
            conn.commit()
        return target

    @classmethod
    def load(
        cls,
        index_dir: Path | None = None,
        embedder: Embedder | None = None,
    ) -> "VaultIndex":
        target = (index_dir or DEFAULT_INDEX_DIR).resolve()
        db_path = target / INDEX_DB_NAME
        if db_path.exists():
            with sqlite3.connect(str(db_path)) as conn:
                meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
                rows = conn.execute(
                    "SELECT chunk_id, source, base_folder, heading, text, tags_json, embedding "
                    "FROM chunks ORDER BY source ASC, chunk_id ASC"
                ).fetchall()
            chunks = [
                DocumentChunk(
                    chunk_id=r[0],
                    source=r[1],
                    base_folder=r[2],
                    heading=r[3],
                    text=r[4],
                    tags=tuple(json.loads(r[5]) if r[5] else []),
                )
                for r in rows
            ]
            vectors = [np.frombuffer(r[6], dtype=np.float32) for r in rows if r[6]]
            matrix = (
                np.vstack(vectors).astype(np.float32)
                if vectors
                else np.zeros((0, 0), dtype=np.float32)
            )
            model_name = meta_rows.get("model_name", DEFAULT_EMBED_MODEL)
            active_embedder = embedder or FastEmbedder(model_name=model_name)
            return cls(chunks=chunks, embeddings=matrix, embedder=active_embedder)

        meta = json.loads((target / "chunks.json").read_text(encoding="utf-8"))
        embeddings = np.load(target / "embeddings.npy")
        chunks = [
            DocumentChunk(
                chunk_id=item["chunk_id"],
                source=item["source"],
                heading=item["heading"],
                text=item["text"],
                base_folder=item.get("base_folder", _base_from_source(item["source"])),
                tags=tuple(item.get("tags") or []),
            )
            for item in meta["chunks"]
        ]
        active_embedder = embedder or FastEmbedder(model_name=meta["model_name"])
        return cls(chunks=chunks, embeddings=embeddings, embedder=active_embedder)

    def search(
        self,
        query: str,
        top_k: int = 3,
        *,
        base_filter: str | None = None,
        tag_filter: str | None = None,
        alpha: float = 0.68,
    ) -> list[SearchResult]:
        """Wyszukiwanie hybrydowe (cosine + BM25) z opcjonalnym filtrem bazy i tagu."""
        if not query.strip() or not self.chunks or self.embeddings.size == 0:
            return []

        norm_base = (base_filter or "").strip().lower()
        norm_tag = (tag_filter or "").strip().lstrip("#").lower()
        allowed_indices = [
            idx
            for idx, ch in enumerate(self.chunks)
            if (not norm_base or ch.base_folder.lower() == norm_base)
            and (not norm_tag or norm_tag in ch.tags)
        ]
        if not allowed_indices:
            return []

        if isinstance(self.embedder, FastEmbedder):
            q_raw = self.embedder.embed_queries([query])
        else:
            q_raw = self.embedder.embed([query])
        q_vec = _normalize_rows(q_raw.astype(np.float32))[0]

        dense_all = self.embeddings @ q_vec
        bm25_all = _bm25_scores(
            query, self._doc_tokens, self._doc_freqs, self._avg_dl
        )
        bm25_max = float(np.max(bm25_all[allowed_indices])) if allowed_indices else 0.0
        if bm25_max > 0:
            bm25_norm = bm25_all / bm25_max
        else:
            bm25_norm = np.zeros_like(bm25_all)

        scored: list[tuple[int, float, float, float]] = []
        for idx in allowed_indices:
            d_score = float(dense_all[idx])
            b_score = float(bm25_norm[idx])
            # Jeśli BM25 nie znalazł żadnych wspólnych terminów, nie zawyżamy score sztucznie
            hybrid = (
                alpha * max(0.0, d_score) + (1.0 - alpha) * b_score
                if bm25_max > 0
                else max(0.0, d_score) * alpha
            )
            scored.append((idx, hybrid, d_score, float(bm25_all[idx])))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            SearchResult(
                chunk=self.chunks[idx],
                score=hybrid,
                dense_score=d_score,
                bm25_score=raw_bm25,
            )
            for idx, hybrid, d_score, raw_bm25 in scored[:top_k]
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
