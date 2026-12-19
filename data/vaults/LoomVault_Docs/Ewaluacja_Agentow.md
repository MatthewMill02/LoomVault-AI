# Ewaluacja Agentów

Rzetelna ocena agenta RAG i narzędzi wymaga rozdzielenia jakości wyszukiwania (retrieval) od jakości generowania odpowiedzi oraz użycia powtarzalnego zbioru testowego.

## Metryki i testy
- **Testy automatyczne bez kosztów API:** Testy jednostkowe i regresyjne wykorzystują `MockClient`, dzięki czemu uruchamiają się deterministycznie przy zerowym koszcie OpenRouter.
- **Rozdzielenie retrieval i odpowiedzi:** Osobno mierzymy, czy właściwe źródło zostało znalezione (np. Hit@k, MRR), oraz czy końcowa odpowiedź zawiera wyłącznie zweryfikowane cytowania lub poprawnie odmawia (`abstain`) dla pytań nieodpowiadalnych.
- **Ślady wykonania (JSONL):** Każdy przebieg zapisuje kroki, dostawcę modelu (`provider`), nazwę modelu (`model`), liczbę tokenów, koszt w USD oraz czas odpowiedzi (`latency_ms`) w katalogu `traces/`.
- **Limity bezpieczeństwa:** Pętla agenta ma twardy limit `12` kroków na zadanie.

## Powiązania
- Wyszukiwanie i cytowania: [[RAG i Cytowania]]
- Architektura pętli: [[Architektura Agentowa]]
