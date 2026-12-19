"""Helper do ładowania, kolorowania i renderowania lokalnych ikon SVG (Lucide, licencja ISC)."""

import base64
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

ICONS_DIR = Path(__file__).resolve().parent / "icons"
_ICON_CACHE: dict[tuple[str, str, int], QIcon] = {}
_PIXMAP_CACHE: dict[tuple[str, str, int], QPixmap] = {}
_HTML_IMG_CACHE: dict[tuple[str, str, int], str] = {}


def load_svg_bytes(name: str, color: str = "#e6e8f0") -> bytes:
    """Czyta plik SVG z `ui/icons/` i podmienia `currentColor` na wskazany kolor hex."""
    path = ICONS_DIR / f"{name}.svg"
    if not path.exists():
        return b""
    raw = path.read_text(encoding="utf-8")
    tinted = raw.replace("currentColor", color)
    return tinted.encode("utf-8")


def svg_pixmap(name: str, color: str = "#e6e8f0", size: int = 16) -> QPixmap:
    """Renderuje ikonę SVG do ostrego QPixmap z cache."""
    key = (name, color, size)
    if key in _PIXMAP_CACHE:
        return _PIXMAP_CACHE[key]

    data = load_svg_bytes(name, color=color)
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    if data:
        renderer = QSvgRenderer(QByteArray(data))
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()

    _PIXMAP_CACHE[key] = pixmap
    return pixmap


def svg_icon(name: str, color: str = "#e6e8f0", size: int = 16) -> QIcon:
    """Zwraca pokolorowaną ikonę QIcon z cache."""
    key = (name, color, size)
    if key in _ICON_CACHE:
        return _ICON_CACHE[key]

    icon = QIcon(svg_pixmap(name, color=color, size=size))
    _ICON_CACHE[key] = icon
    return icon


def svg_html_img(name: str, color: str = "#e6e8f0", size: int = 14) -> str:
    """Zwraca tag `<img>` ze zrenderowaną ikoną SVG (2x DPI) do osadzenia w QTextEdit HTML."""
    key = (name, color, size)
    if key in _HTML_IMG_CACHE:
        return _HTML_IMG_CACHE[key]

    pm = svg_pixmap(name, color=color, size=size * 2)
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pm.save(buf, "PNG")
    buf.close()
    encoded = base64.b64encode(bytes(ba)).decode("ascii")
    tag = (
        f'<img src="data:image/png;base64,{encoded}" '
        f'width="{size}" height="{size}" style="vertical-align: middle;" />'
    )
    _HTML_IMG_CACHE[key] = tag
    return tag


def icon_size(size: int = 16) -> QSize:
    return QSize(size, size)
