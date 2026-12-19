"""Obsługa załączanych plików (dokumenty + obrazy) przeciąganych z Eksploratora."""

from pathlib import Path

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SUPPORTED_DOC_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}
SUPPORTED_ATTACHMENT_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_DOC_EXTENSIONS


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS


def is_document_file(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS


def is_supported_attachment(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_ATTACHMENT_EXTENSIONS


def _table_to_markdown(table) -> str:
    """Konwertuje tabelę python-docx na poprawną tabelę Markdown."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [
            " ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join("---" for _ in range(col_count)) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _extract_docx_markdown(path: Path) -> str:
    """Odczytuje akapity, nagłówki i tabele z DOCX w dokładnej kolejności dokumentu."""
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
            blocks.append(content)
        elif isinstance(child, CT_Tbl):
            md_table = _table_to_markdown(Table(child, doc))
            if md_table:
                blocks.append(md_table)
    return "\n\n".join(blocks)


def extract_document_text(path: Path, max_chars: int = 12000) -> str:
    """Wyodrębnia czytelny tekst (w tym tabele z DOCX jako Markdown) z pliku."""
    ext = path.suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif ext == ".docx":
        text = _extract_docx_markdown(path)
    elif ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
    else:
        raise ValueError(f"Nieobsługiwany typ dokumentu: {path.suffix}")

    cleaned = text.strip()
    if len(cleaned) > max_chars:
        return (
            cleaned[:max_chars]
            + f"\n\n[... treść skrócona do {max_chars} znaków z {len(cleaned)} ...]"
        )
    return cleaned
