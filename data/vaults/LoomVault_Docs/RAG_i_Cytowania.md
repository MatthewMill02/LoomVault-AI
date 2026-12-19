# RAG i Cytowania

Retrieval-Augmented Generation (RAG) pozwala ugruntować odpowiedzi agenta w rzeczywistych fragmentach dokumentów z bazy wiedzy, zamiast polegać na niepewnej pamięci parametrycznej modelu.

## Indeksowanie i wyszukiwanie w LoomVault AI
- **Chunking:** Notatki Markdown są dzielone według nagłówków `##` oraz maksymalnej długości fragmentu. Każdy fragment zachowuje nazwę pliku źródłowego (`source`) oraz nagłówek (`heading`).
- **Lokalne embeddingi (FastEmbed):** Wektory są generowane lokalnie za pomocą biblioteki FastEmbed. Model jest buforowany w katalogu `.cache/fastembed`, dzięki czemu nie pobiera się ponownie i nie zużywa budżetu OpenRouter.
- **Podobieństwo kosinusowe:** Wyszukiwanie zwraca najlepiej dopasowane fragmenty wraz ze ścieżką źródłową i wynikiem dopasowania (`score`).

## Weryfikacja cytowań i strategia odmowy (Abstain)
- Kod Pythona deterministycznie sprawdza każde cytowanie w odpowiedzi modelu (`[source: nazwa.md]` lub `[[nazwa.md]]`).
- Odpowiedź może cytować **wyłącznie** źródła, które faktycznie zostały pobrane w bieżącym uruchomieniu.
- Jeśli brakuje wystarczających dowodów w bazie wiedzy, agent powinien wykonać ponowne wyszukiwanie (`search_again`), a gdy to nie pomoże — jawnie odmówić odpowiedzi (`abstain`) i wskazać brakujące informacje.

## Powiązania
- Ocena jakości: [[Ewaluacja Agentów]]
- Bezpieczeństwo: [[Bezpieczeństwo Agentów]]
