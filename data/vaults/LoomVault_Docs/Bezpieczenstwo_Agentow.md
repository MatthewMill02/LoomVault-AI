# Bezpieczeństwo Agentów

Kluczową zasadą bezpiecznych systemów agentowych jest oddzielenie probabilistycznych decyzji modelu LLM od deterministycznej kontroli w kodzie Pythona.

## Mechanizmy ochrony w LoomVault AI
- **Sandboxing ścieżek:** Każda operacja plikowa jest ograniczona do katalogu baz wiedzy (domyślnie `data/vaults/`) poprzez `target_path.is_relative_to(base_dir)`. Ścieżki bezwzględne i próby `../` zwracają `permission_denied`.
- **Dozwolone rozszerzenia:** Zapis i usuwanie dozwolone są wyłącznie dla plików `.md`, `.markdown` oraz `.txt`.
- **Walidacja Pydantic (`extra="forbid"`):** Nieznane lub sfałszowane argumenty (np. `confirmed=True` dodane przez model) są odrzucane jako `invalid_arguments`.
- **Potwierdzenie człowieka (Human-in-the-Loop):** Narzędzia kategorii `sensitive` (np. `delete_vault_note`) wymagają realnego potwierdzenia w CLI (`[t/N]`) lub oknie dialogowym PySide6. Brak callbacku zwraca `confirmation_required`.

## Powiązania
- Narzędzia i uprawnienia: [[Protokół MCP]]
- Kontrola pętli i śladów: [[Architektura Agentowa]]
