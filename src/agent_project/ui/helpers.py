"""Wspólne funkcje pomocnicze dla warstwy UI LoomVault AI."""

import shutil
from pathlib import Path


def format_size(num_bytes: int) -> str:
    """Formatuje rozmiar pliku w czytelnych jednostkach B/KB/MB/GB."""
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def badge_style(fg: str, bg: str, border: str) -> str:
    """Zwraca prosty styl CSS dla plakietki statusu."""
    return (
        f"color: {fg}; background-color: {bg}; border: 1px solid {border};"
        "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
    )


def lerp_hex(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    """Liniowo interpoluje między dwoma kolorami RGB i zwraca kod hex."""
    r = round(c1[0] + (c2[0] - c1[0]) * t)
    g = round(c1[1] + (c2[1] - c1[1]) * t)
    b = round(c1[2] + (c2[2] - c1[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def copy_vault_recursive(src: Path, dst: Path) -> None:
    """Kopiuje zawartość katalogu baz wiedzy do sandboxa z pominięciem plików ukrytych."""
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return
    for item in src.rglob("*"):
        if not item.is_file():
            continue
        rel = item.relative_to(src)
        if any(part.startswith(".") for part in rel.parts):
            continue
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)


def unique_target_path(target_dir: Path, filename: str) -> Path:
    """Zwraca niekolizyjną ścieżkę docelową w folderze (dokleja `_2`, `_3`, ...)."""
    candidate = target_dir / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    idx = 2
    while True:
        alt = target_dir / f"{stem}_{idx}{suffix}"
        if not alt.exists():
            return alt
        idx += 1
