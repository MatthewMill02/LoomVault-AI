"""Konwersja dokumentów i arkuszy do czystego Markdown z opcjonalnym frontmatterem YAML.

Obsługiwane formaty:
- Tekstowe: `.txt`, `.md`, `.markdown`
- Dokumenty: `.docx` (nagłówki, akapity i tabele w kolejności XML), `.pdf` (strony z metadanymi)
- Arkusze i tabele: `.csv` (autodetekcja separatora), `.xlsx` (arkusz po arkuszu jako tabele MD)
- Prezentacje: `.pptx` (slajd po slajdzie: tytuł, wypunktowania, tabele, notatki prelegenta)
- Obrazy (VLM): `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`
"""

import csv
import io
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_DOC_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".pdf",
    ".docx",
    ".csv",
    ".xlsx",
    ".pptx",
}
SUPPORTED_ATTACHMENT_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_DOC_EXTENSIONS

_MAX_EXCEL_ROWS_PER_SHEET = 500
_MAX_CSV_ROWS = 1000


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_document_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS


def is_supported_attachment(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS


def _escape_md_cell(value: Any) -> str:
    if value is None:
        return ""
    text = " ".join(str(value).split())
    return text.replace("|", "\\|")


def _rows_to_markdown_table(rows: list[list[Any]]) -> str:
    """Konwertuje listę wierszy na poprawną tabelę Markdown."""
    cleaned = [[_escape_md_cell(c) for c in row] for row in rows if any(c is not None and str(c).strip() for c in row)]
    if not cleaned:
        return ""
    col_count = max(len(r) for r in cleaned)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _table_to_markdown(table: Any) -> str:
    """Konwertuje tabelę python-docx lub python-pptx na tabelę Markdown."""
    rows = [[cell.text for cell in row.cells] for row in table.rows]
    return _rows_to_markdown_table(rows)


def _extract_docx_markdown(path: Path) -> str:
    """Odczytuje akapity, nagłówki, listy i tabele z DOCX w dokładnej kolejności dokumentu."""
    from docx import Document  # type: ignore[import-untyped]
    from docx.oxml.table import CT_Tbl  # type: ignore[import-untyped]
    from docx.oxml.text.paragraph import CT_P  # type: ignore[import-untyped]
    from docx.table import Table  # type: ignore[import-untyped]
    from docx.text.paragraph import Paragraph  # type: ignore[import-untyped]

    doc = Document(str(path))
    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            content = p.text.strip()
            if not content:
                continue
            style_name = (p.style.name if p.style else "") or ""
            if style_name.startswith("Heading "):
                suffix = style_name.removeprefix("Heading ").strip()
                if suffix.isdigit():
                    level = max(1, min(6, int(suffix)))
                    blocks.append(f"{'#' * level} {content}")
                    continue
            elif style_name == "Title":
                blocks.append(f"# {content}")
                continue
            elif style_name.startswith("Subtitle"):
                blocks.append(f"## {content}")
                continue
            elif "List Bullet" in style_name:
                blocks.append(f"- {content}")
                continue
            elif "List Number" in style_name:
                blocks.append(f"1. {content}")
                continue
            blocks.append(content)
        elif isinstance(child, CT_Tbl):
            md_table = _table_to_markdown(Table(child, doc))
            if md_table:
                blocks.append(md_table)
    return "\n\n".join(blocks)


def _extract_pdf_markdown(path: Path) -> str:
    """Wyodrębnia pełny tekst ze wszystkich stron PDF z zachowaniem podziału na strony."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    blocks: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if not raw:
            continue
        # Normalizacja nadmiarowych spacji / pustych linii bez gubienia akapitów
        lines = [line.rstrip() for line in raw.splitlines()]
        cleaned_page = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if len(reader.pages) > 1:
            blocks.append(f"## Strona {idx}\n\n{cleaned_page}")
        else:
            blocks.append(cleaned_page)
    return "\n\n".join(blocks)


def _extract_csv_markdown(path: Path, max_rows: int = _MAX_CSV_ROWS) -> str:
    """Konwertuje plik CSV na tabelę Markdown z autodetekcją separatora."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    if not raw.strip():
        return ""
    sample = raw[:4096]
    delimiter = ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        if sample.count(";") > sample.count(","):
            delimiter = ";"
        elif sample.count("\t") > sample.count(","):
            delimiter = "\t"

    reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
    rows: list[list[Any]] = []
    truncated = False
    for idx, row in enumerate(reader):
        if idx >= max_rows:
            truncated = True
            break
        rows.append(row)

    table_md = _rows_to_markdown_table(rows)
    if truncated:
        return f"{table_md}\n\n*(Tabela obcięta do pierwszych {max_rows} wierszy)*"
    return table_md


def _extract_xlsx_markdown(
    path: Path,
    max_rows_per_sheet: int = _MAX_EXCEL_ROWS_PER_SHEET,
) -> str:
    """Konwertuje wszystkie arkusze pliku XLSX na sekcje i tabele Markdown."""
    from openpyxl import load_workbook  # type: ignore[import-untyped]

    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    try:
        sections: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows: list[list[Any]] = []
            truncated = False
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx >= max_rows_per_sheet:
                    truncated = True
                    break
                rows.append(list(row))
            table_md = _rows_to_markdown_table(rows)
            if not table_md:
                continue
            section = f"## Arkusz: {sheet_name}\n\n{table_md}"
            if truncated:
                section += f"\n\n*(Arkusz obcięty do pierwszych {max_rows_per_sheet} wierszy)*"
            sections.append(section)
        return "\n\n".join(sections)
    finally:
        wb.close()


def _extract_pptx_markdown(path: Path) -> str:
    """Konwertuje prezentację PPTX na Markdown (slajdy, listy, tabele, notatki)."""
    from pptx import Presentation  # type: ignore[import-untyped]

    prs = Presentation(str(path))
    slides_md: list[str] = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        title_text = ""
        if slide.shapes.title is not None and slide.shapes.title.has_text_frame:
            title_text = slide.shapes.title.text_frame.text.strip()
        heading = f"## Slajd {slide_idx}: {title_text}" if title_text else f"## Slajd {slide_idx}"
        parts: list[str] = [heading]

        for shape in slide.shapes:
            if shape == slide.shapes.title:
                continue
            if shape.has_text_frame:
                lines: list[str] = []
                for p in shape.text_frame.paragraphs:
                    txt = p.text.strip()
                    if not txt:
                        continue
                    indent = "  " * min(int(p.level or 0), 4)
                    lines.append(f"{indent}- {txt}")
                if lines:
                    parts.append("\n".join(lines))
            elif shape.has_table:
                md_table = _table_to_markdown(shape.table)
                if md_table:
                    parts.append(md_table)

        if slide.has_notes_slide:
            notes_frame = slide.notes_slide.notes_text_frame
            notes_text = (notes_frame.text if notes_frame else "").strip()
            if notes_text:
                parts.append(f"### Notatki prelegenta\n\n{notes_text}")

        slides_md.append("\n\n".join(parts))

    return "\n\n".join(slides_md)


def build_frontmatter(
    *,
    title: str,
    source_file: str | None = None,
    tags: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Buduje prosty, kompatybilny z Obsidian blok frontmatter YAML."""
    safe_title = title.replace('"', '\\"').strip()
    lines = ["---", f'title: "{safe_title}"']
    if source_file:
        safe_src = source_file.replace('"', '\\"').strip()
        lines.append(f'source: "{safe_src}"')
    lines.append(f'created: "{datetime.now(UTC).strftime("%Y-%m-%d")}"')
    if tags:
        clean_tags = [t.strip().lstrip("#") for t in tags if t.strip()]
        if clean_tags:
            lines.append("tags:")
            for tag in clean_tags:
                lines.append(f"  - {tag}")
    if extra:
        for key, value in extra.items():
            if value is None:
                continue
            val_str = str(value).replace('"', '\\"')
            lines.append(f'{key}: "{val_str}"')
    lines.append("---")
    return "\n".join(lines)


def extract_document_text(path: Path, max_chars: int | None = None) -> str:
    """Wyodrębnia pełną treść dokumentu jako czytelny Markdown.

    Domyślnie `max_chars=None` (brak twardego ucinania). Parametr `max_chars`
    można podać wyłącznie wtedy, gdy np. doklejamy podgląd do kontekstu czatu.
    """
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx":
        text = _extract_docx_markdown(path)
    elif ext == ".pdf":
        text = _extract_pdf_markdown(path)
    elif ext == ".csv":
        text = _extract_csv_markdown(path)
    elif ext == ".xlsx":
        text = _extract_xlsx_markdown(path)
    elif ext == ".pptx":
        text = _extract_pptx_markdown(path)
    else:
        raise ValueError(f"Nieobsługiwany typ dokumentu: {path.suffix}")

    cleaned = text.strip()
    if max_chars is not None and len(cleaned) > max_chars:
        return (
            cleaned[:max_chars]
            + f"\n\n[... treść skrócona do {max_chars} znaków z {len(cleaned)} ...]"
        )
    return cleaned


def convert_file_to_markdown(
    path: Path,
    *,
    title: str | None = None,
    tags: list[str] | None = None,
    include_frontmatter: bool = True,
) -> str:
    """Konwertuje plik źródłowy na gotową notatkę Markdown (bez ucinania)."""
    body = extract_document_text(path, max_chars=None)
    note_title = (title or path.stem.replace("_", " ").replace("-", " ")).strip()
    ext = path.suffix.lower()
    # Jeśli plik już miał frontmatter YAML, nie dokładamy drugiego
    if ext in {".md", ".markdown"} and body.lstrip().startswith("---\n"):
        return body + "\n"

    parts: list[str] = []
    if include_frontmatter:
        auto_tags = list(tags or [])
        ext_tag = ext.lstrip(".")
        if ext_tag and ext_tag not in {"md", "markdown"} and ext_tag not in auto_tags:
            auto_tags.append(ext_tag)
        parts.append(
            build_frontmatter(
                title=note_title,
                source_file=path.name,
                tags=auto_tags,
            )
        )
    if body and not body.lstrip().startswith("# "):
        parts.append(f"# {note_title}")
    if body:
        parts.append(body)
    return "\n\n".join(parts).rstrip() + "\n"


def split_text_for_context(text: str, chunk_chars: int = 16000) -> list[str]:
    """Dzieli długi tekst na fragmenty po akapitach bez utraty treści."""
    if len(text) <= chunk_chars:
        return [text]
    chunks: list[str] = []
    paragraphs = text.split("\n\n")
    buf = ""
    for para in paragraphs:
        if buf and len(buf) + len(para) + 2 > chunk_chars:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    if buf:
        chunks.append(buf)
    return chunks
