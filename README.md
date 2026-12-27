# Biblioteka grafowa

Aplikacja do obsługi biblioteki z systemem rekomendacji książek opartym na grafie. Dane (czytelnicy, książki, autorzy, gatunki, egzemplarze, znajomości) są przechowywane w bazie grafowej **Neo4j**, a rekomendacje i analizy liczone w Pythonie.

## Funkcje

- **Rekomendacje książek**: pięć strategii (podobne książki, podobni czytelnicy, znajomi, Personalized PageRank, zapytanie Cypher) i strategia hybrydowa, każda rekomendacja z wyjaśnieniem
- **Obsługa biblioteki**: wypożyczenia, zwroty, rezerwacje z automatyczną kolejką, oceny 1–5
- **Wizualizacja grafu**: graf czytelnika i ścieżki prowadzące do rekomendacji
- **Analiza danych**: statystyki, popyt na egzemplarz, sieć znajomych, kluby czytelnicze (algorytm Louvain z Neo4j Graph Data Science), ewaluacja skuteczności rekomendacji

## Technologie

Python 3.13 · Neo4j 2026.10 (Cypher, Graph Data Science, APOC) · NetworkX · pandas · Streamlit · pyvis

## Wymagania

- Python 3.11–3.13
- Neo4j Desktop z instancją Neo4j oraz pluginami **APOC** i **Graph Data Science**
- Zbiór danych [goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k) (również na Kaggle)

## Instalacja

1. Skopiuj z goodbooks-10k pliki `books.csv`, `ratings.csv`, `tags.csv`, `book_tags.csv`, `to_read.csv` do folderu `data/raw/`.
2. Utwórz środowisko i zainstaluj zależności:
   ```
   python -m venv .venv
   .venv\Scripts\activate        (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Przygotuj dane:
   ```
   python src/prepare_data.py
   ```
4. W Neo4j Desktop utwórz instancję, zainstaluj pluginy APOC i Graph Data Science i uruchom ją. Hasło wpisz w `src/config.py` (`NEO4J_PASSWORD`) albo w zmiennej środowiskowej o tej nazwie.
5. Sprawdź połączenie i wgraj dane do bazy:
   ```
   python src/check_neo4j.py
   python src/neo4j_import.py
   ```

## Uruchomienie

Przy uruchomionej instancji Neo4j:
```
streamlit run app.py
```
Aplikacja otworzy się w przeglądarce pod adresem `http://localhost:8501`.

Aby przywrócić stan początkowy bazy, uruchom ponownie `python src/neo4j_import.py`.

## Struktura projektu

```
app.py                  interfejs użytkownika (Streamlit)
requirements.txt        zależności
src/
  prepare_data.py       przygotowanie danych z goodbooks-10k
  neo4j_import.py       import danych do Neo4j
  config.py             konfiguracja połączenia z bazą
  check_neo4j.py        test połączenia
  db.py                 warstwa bazy danych (odczyt grafu, zapis operacji, zapytania Cypher)
  graph_builder.py      budowa grafu NetworkX
  library.py            reguły biblioteki (wypożyczenia, rezerwacje, oceny)
  recommender.py        strategie rekomendacji
  visualize.py          wizualizacja grafu
  analysis.py           analiza danych i społeczności
  evaluate.py           ewaluacja rekomendacji
```

## Dane

Książki, autorzy, oceny i listy „chcę przeczytać” pochodzą ze zbioru goodbooks-10k (Goodreads). Sieć znajomych, egzemplarze i historia wypożyczeń są generowane przez `prepare_data.py`, ponieważ zbiór ich nie zawiera.

## Autor

Jakub Furmański
