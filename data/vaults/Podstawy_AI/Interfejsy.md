# Interfejsy w Programowaniu

Interfejs to zestaw „mechanizmów” służących do interakcji. Można to porównać do zestawu przycisków i pokręteł na kuchence mikrofalowej.

## Interfejsy w Programowaniu (API)

W kontekście programowania, pojęcie interfejsu często wiąże się z **API** (Application Programming Interface).

### Interfejsy w Javie

W języku Java interfejs to zestaw metod **bez ich implementacji** (bez kodu definiującego zachowanie metody). Właściwa implementacja metod danego interfejsu musi znajdować się w klasie, która ten interfejs implementuje.

**Definicja:**
```java
public interface Clock {
    long secondsElapsedSince(LocalDateTime date);
}
```
*   **Wyjaśnienie:** Powyższy przykład definiuje interfejs `Clock` z jedną metodą `secondsElapsedSince`, która przyjmuje `LocalDateTime` i zwraca `long` (liczbę sekund).
*   **Uwaga:** Wszystkie metody w interfejsie są domyślnie `public`, więc użycie słowa kluczowego `public` jest opcjonalne.

### Elementy Interfejsu

Poza zwykłymi metodami, interfejsy mogą zawierać:
*   Metody domyślne (default methods)
*   Metody prywatne (private methods)
*   Metody statyczne (static methods)
*   Stałe (constants)

---
*Źródło: inbox/intersejsy.txt*
