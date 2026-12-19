"""Formatowanie tekstu w stylu Antigravity dla okien QTextEdit / QTextBrowser.

Bezpiecznie escapuje HTML i wyróżnia:
- nagłówki (jasne, pogrubione),
- **pogrubienia** (czysta biel),
- `inline code` (monospace, ciepły bursztyn na subtelnym tle),
- [[wikilinks]] oraz ścieżki plików (wyraźny błękit),
- [source: plik.md] (szmaragdowa etykieta cytowania),
- bloki kodu oraz elegancki JSON z kolorowaniem składni.
"""

import html
import json
import re
from typing import Any

from PySide6.QtWidgets import QTextEdit

MONO_FONT = "'Cascadia Code', 'JetBrains Mono', 'Consolas', monospace"
SANS_FONT = "'Segoe UI', 'Inter', Arial, sans-serif"

_COLOR_TEXT = "#dcdce0"
_COLOR_HEADING = "#f5f5f7"
_COLOR_MUTED = "#8d919e"
_COLOR_BOLD = "#ffffff"
_COLOR_CODE_FG = "#e8c27a"
_COLOR_CODE_BG = "#2b2b2f"
_COLOR_LINK = "#5eb5ff"
_COLOR_CITE_FG = "#6ee7b7"
_COLOR_CITE_BG = "#162a23"

_INLINE_TOKEN_RE = re.compile(
    r"(`[^`\n]+`)"
    r"|(\[source:\s*[^\]]+?\])"
    r"|(\[\[[^\]\n]+\]\])"
    r"|(\*\*[^*\n]+\*\*)"
    r"|((?<!\*)\*[^*\n]+\*(?!\*))"
    r"|(\b(?:src|data|docs|tests|evidence|traces|analiza|models)/[A-Za-z0-9_.\-/]+)"
    r"|((?<![\w/\\])(?:[A-Za-z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ_.\-]+/)*[A-Za-z0-9ąćęłńóśźżĄĆĘŁŃÓŚŹŻ_.\-]+\.(?:md|markdown|txt)(?![\w]))",
    re.IGNORECASE,
)


def code_pill(text: str) -> str:
    """Zwraca inline chip w czcionce monospace i ciepłym bursztynowym kolorze."""
    safe = html.escape(text)
    return (
        f"<span style='font-family:{MONO_FONT}; font-size:12px; "
        f"color:{_COLOR_CODE_FG}; background-color:{_COLOR_CODE_BG}; "
        f"padding:1px 5px;'>{safe}</span>"
    )


def link_span(text: str) -> str:
    """Zwraca wyróżniony błękitny link (wikilink lub ścieżka pliku)."""
    safe = html.escape(text)
    return f"<span style='color:{_COLOR_LINK}; font-weight:600;'>{safe}</span>"


def cite_pill(text: str) -> str:
    """Zwraca mały, dyskretny link 'źródło' — pełna ścieżka pojawia się po najechaniu myszą."""
    raw_src = re.sub(r"^\[source:\s*|\s*\]$", "", text.strip(), flags=re.IGNORECASE)
    safe_src = html.escape(raw_src, quote=True)
    return (
        f"<a href='source:{safe_src}' title='Źródło: {safe_src}' "
        f"style='font-family:{SANS_FONT}; font-size:10px; "
        f"color:{_COLOR_CITE_FG}; background-color:{_COLOR_CITE_BG}; "
        f"font-weight:600; text-decoration:none;'>"
        f"&nbsp;źródło&nbsp;</a>"
    )


def note_ref_pill(text: str) -> str:
    """Zwraca pogrubioną, pokolorowaną referencję do istniejącego pliku notatki (.md/.txt)."""
    safe = html.escape(text)
    return (
        f"<b style='color:{_COLOR_LINK}; font-family:{MONO_FONT}; font-size:12px;'>"
        f"{safe}</b>"
    )


_PLAIN_SPLIT_RE = re.compile(r"([ \t\r\n,;()\[\]{}\"'?!:<>]+)")


def _escape_with_known_tokens(
    segment: str,
    known_notes: set[str] | None = None,
) -> str:
    if not segment or not known_notes:
        return html.escape(segment)
    parts = _PLAIN_SPLIT_RE.split(segment)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        norm = part.replace("\\", "/").lower()
        norm_no_slash = norm.rstrip("/")
        if norm in known_notes or (norm_no_slash and norm_no_slash in known_notes):
            out.append(note_ref_pill(part))
        else:
            out.append(html.escape(part))
    return "".join(out)


def format_inline_markdown(
    raw_line: str,
    known_notes: set[str] | None = None,
) -> str:
    """Przetwarza pojedynczą linię tekstu na bezpieczny, stylowany HTML."""
    out: list[str] = []
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(raw_line):
        if match.start() > pos:
            out.append(_escape_with_known_tokens(raw_line[pos : match.start()], known_notes))

        g_code, g_cite, g_wiki, g_bold, g_italic, g_path, g_note = match.groups()
        if g_code:
            out.append(code_pill(g_code[1:-1]))
        elif g_cite:
            out.append(cite_pill(g_cite))
        elif g_wiki:
            out.append(link_span(g_wiki))
        elif g_bold:
            out.append(
                f"<b style='color:{_COLOR_BOLD};'>{html.escape(g_bold[2:-2])}</b>"
            )
        elif g_italic:
            out.append(f"<i style='color:#c7c9d1;'>{html.escape(g_italic[1:-1])}</i>")
        elif g_path:
            out.append(link_span(g_path))
        elif g_note:
            norm = g_note.replace("\\", "/").lower()
            if known_notes is None or norm in known_notes:
                out.append(note_ref_pill(g_note))
            else:
                out.append(html.escape(g_note))
        pos = match.end()

    if pos < len(raw_line):
        out.append(_escape_with_known_tokens(raw_line[pos:], known_notes))
    return "".join(out)


def render_rich_markdown(
    text: str,
    known_notes: set[str] | None = None,
) -> str:
    """Konwertuje tekst / Markdown na przejrzysty, wielowarstwowy HTML w stylu Antigravity."""
    lines = (text or "").splitlines()
    blocks: list[str] = []
    in_code = False
    code_buf: list[str] = []
    list_buf: list[str] = []

    def _flush_list() -> None:
        if list_buf:
            items = "".join(
                f"<li style='margin:2px 0; color:{_COLOR_TEXT};'>{it}</li>"
                for it in list_buf
            )
            blocks.append(
                f"<ul style='margin-top:4px; margin-bottom:6px; padding-left:18px;'>{items}</ul>"
            )
            list_buf.clear()

    def _flush_code() -> None:
        if code_buf:
            body = html.escape("\n".join(code_buf))
            blocks.append(
                f"<div style='font-family:{MONO_FONT}; font-size:12px; "
                f"color:{_COLOR_CODE_FG}; background-color:#1f1f23; "
                f"border:1px solid #323238; border-radius:6px; "
                f"padding:8px 10px; margin:6px 0; white-space:pre-wrap;'>{body}</div>"
            )
            code_buf.clear()

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("```"):
            _flush_list()
            if in_code:
                _flush_code()
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_buf.append(raw)
            continue

        if not stripped:
            _flush_list()
            blocks.append("<div style='height:6px;'></div>")
            continue

        if stripped in {"---", "***"}:
            _flush_list()
            blocks.append(
                "<hr style='border:none; border-top:1px solid #2e2e34; margin:8px 0;'>"
            )
            continue

        if stripped.startswith("### "):
            _flush_list()
            blocks.append(
                f"<div style='color:{_COLOR_HEADING}; font-size:13px; font-weight:700; "
                f"margin:8px 0 3px 0;'>{format_inline_markdown(stripped[4:], known_notes)}</div>"
            )
        elif stripped.startswith("## "):
            _flush_list()
            blocks.append(
                f"<div style='color:{_COLOR_HEADING}; font-size:14px; font-weight:700; "
                f"margin:10px 0 4px 0;'>{format_inline_markdown(stripped[3:], known_notes)}</div>"
            )
        elif stripped.startswith("# "):
            _flush_list()
            blocks.append(
                f"<div style='color:{_COLOR_HEADING}; font-size:16px; font-weight:700; "
                f"margin:8px 0 5px 0;'>{format_inline_markdown(stripped[2:], known_notes)}</div>"
            )
        elif re.match(r"^[-*•]\s+", stripped):
            item_text = re.sub(r"^[-*•]\s+", "", stripped)
            list_buf.append(format_inline_markdown(item_text, known_notes))
        elif re.match(r"^\d+\.\s+", stripped):
            list_buf.append(format_inline_markdown(stripped, known_notes))
        else:
            _flush_list()
            blocks.append(
                f"<div style='color:{_COLOR_TEXT}; line-height:1.5; margin:2px 0;'>"
                f"{format_inline_markdown(raw, known_notes)}</div>"
            )

    if in_code:
        _flush_code()
    _flush_list()

    return (
        f"<div style='font-family:{SANS_FONT}; font-size:13px; "
        f"color:{_COLOR_TEXT}; line-height:1.5;'>{''.join(blocks)}</div>"
    )


def format_json_inline(value: Any) -> str:
    """Formatuje JSON / dict z czytelnym kolorowaniem składni (monospace)."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return code_pill("{}")
        try:
            parsed = json.loads(stripped)
            text = json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            return code_pill(stripped)
    else:
        text = json.dumps(value, ensure_ascii=False)

    safe = html.escape(text)
    # Kolorowanie kluczy JSON na błękit, a wartości napisowych na bursztyn
    safe = re.sub(
        r"&quot;([^&]+?)&quot;(\s*:)",
        lambda m: (
            f"<span style='color:#7dd3fc;'>&quot;{m.group(1)}&quot;</span>{m.group(2)}"
        ),
        safe,
    )
    safe = re.sub(
        r"(:\s*)&quot;(.*?)&quot;",
        lambda m: (
            f"{m.group(1)}<span style='color:{_COLOR_CODE_FG};'>&quot;{m.group(2)}&quot;</span>"
        ),
        safe,
    )
    return (
        f"<span style='font-family:{MONO_FONT}; font-size:11.5px; "
        f"background-color:{_COLOR_CODE_BG}; color:#d4d6de; "
        f"padding:1px 5px;'>{safe}</span>"
    )


def apply_rich_document_css(widget: QTextEdit) -> None:
    """Ustawia spokojną typografię bazową i czytelne marginesy w QTextEdit/QTextBrowser."""
    widget.document().setDefaultStyleSheet(
        f"""
        body {{
            font-family: {SANS_FONT};
            font-size: 13px;
            color: {_COLOR_TEXT};
            line-height: 1.5;
        }}
        h1, h2, h3 {{
            color: {_COLOR_HEADING};
            font-weight: 700;
            margin-top: 10px;
            margin-bottom: 4px;
        }}
        code {{
            font-family: {MONO_FONT};
            font-size: 12px;
            color: {_COLOR_CODE_FG};
            background-color: {_COLOR_CODE_BG};
        }}
        a {{
            color: {_COLOR_LINK};
            text-decoration: none;
            font-weight: 600;
        }}
        """
    )
    widget.document().setDocumentMargin(10)
