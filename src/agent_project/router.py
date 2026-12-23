"""Deterministyczny router trybu uniwersalnego 'Agent' w LoomVault AI.

Decyduje, który z 3 wyspecjalizowanych trybów uruchomić na podstawie celu
użytkownika i obecności załączonego obrazu:
- `vlm`: analiza obrazu/slajdu z walidacją Pydantic i barierami bezpieczeństwa,
- `rag`: pytania informacyjne/wyszukiwanie w bazie wiedzy z cytowaniami i Abstain,
- `create`: tworzenie, edycja, usuwanie, listowanie notatek i zadania mieszane.
"""

import re
from typing import Literal

RouteTarget = Literal["create", "rag", "vlm"]

ROUTE_LABELS: dict[RouteTarget, str] = {
    "create": "Tworzenie",
    "rag": "RAG",
    "vlm": "VLM",
}

# Jawne czasowniki operacji / modyfikacji / zarządzania bazą wiedzy
_CREATE_ACTION_RE = re.compile(
    r"\b("
    r"utwórz|utworz|stwórz|stworz|dodaj|dopisz|zapisz|zredaguj|"
    r"edytuj|zmień|zmien|zaktualizuj|popraw|przepisz|podmień|podmien|zastąp|zastap|"
    r"przenieś|przenies|przesuń|przesun|przemianuj|konwertuj|przekonwertuj|"
    r"cofnij|przywróć|przywroc|undo|"
    r"usuń|usun|skasuj|wykasuj|wyczyść|wyczysc|"
    r"wylistuj|inbox|nowa_notatka|martwe\s+linki|osierocone|analiza\s+linków|audyt\s+bazy|"
    r"historia\s+zmian|ostatnie\s+zmiany|"
    r"create|append|write|save|edit|update|replace|move|rename|convert|undo|"
    r"delete|remove|list\s+notes|broken\s+links|orphan"
    r")\b|"
    r"\blista\s+(notatek|plików|plikow|baz)\b",
    re.IGNORECASE,
)

# Pytania wyszukiwawczo-informacyjne kierowane do RAG (LangGraph)
_RAG_QUESTION_PREFIX_RE = re.compile(
    r"^\s*("
    r"czy|co|kto|jak|jaki|jaka|jakie|jakim|gdzie|kiedy|dlaczego|ile|"
    r"podaj|wyjaśnij|wyjasnij|streść|stresc|opisz|wytłumacz|wytlumacz|"
    r"what|who|how|where|when|why|which|explain|summarize|describe"
    r")\b",
    re.IGNORECASE,
)


def route_universal_request(goal: str, *, has_image: bool = False) -> RouteTarget:
    """Wybiera najlepszy tryb wykonania dla uniwersalnego trybu `Agent`."""
    if has_image:
        return "vlm"

    cleaned = (goal or "").strip()
    if not cleaned:
        return "create"

    # Zadania z akcją (np. "wyjaśnij MCP i zapisz notatkę") trafiają do `Tworzenie`
    if _CREATE_ACTION_RE.search(cleaned):
        return "create"

    if cleaned.endswith("?") or _RAG_QUESTION_PREFIX_RE.search(cleaned):
        return "rag"

    return "create"
