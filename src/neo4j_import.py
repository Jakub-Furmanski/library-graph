"""
Krok 5: import danych do Neo4j.

Wczytuje CSV z data/processed/ i tworzy w bazie graf:

    (:User {id, name})
    (:Book {id, title, author, year, avg_rating})
    (:Author {name})
    (:Genre {name})
    (:Copy {id})

    (:User)-[:RATED {rating}]->(:Book)
    (:User)-[:WANTS_TO_READ]->(:Book)
    (:User)-[:FRIENDS_WITH]->(:User)        zapisana raz, w zapytaniach czytamy bez kierunku
    (:Book)-[:WRITTEN_BY]->(:Author)
    (:Book)-[:HAS_GENRE]->(:Genre)
    (:Copy)-[:COPY_OF]->(:Book)
    (:User)-[:BORROWED {date_from, date_to}]->(:Copy)   date_to = null -> wypożyczenie aktywne
    (:User)-[:RESERVED {date}]->(:Book)

UWAGA: skrypt najpierw CZYŚCI bazę, potem wgrywa wszystko od nowa.
Uruchomienie:  python src/neo4j_import.py     (instancja w Neo4j Desktop musi być RUNNING)
"""
import json
import time

import pandas as pd
from neo4j import GraphDatabase

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from graph_builder import DATA

BATCH = 5000

CONSTRAINTS = [
    "CREATE CONSTRAINT user_id IF NOT EXISTS FOR (n:User) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT book_id IF NOT EXISTS FOR (n:Book) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT author_name IF NOT EXISTS FOR (n:Author) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT genre_name IF NOT EXISTS FOR (n:Genre) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT copy_id IF NOT EXISTS FOR (n:Copy) REQUIRE n.id IS UNIQUE",
]

# (plik CSV, zapytanie). Każde zapytanie dostaje paczkę wierszy jako $rows.
STEPS = [
    ("users", """
        UNWIND $rows AS r
        CREATE (:User {id: r.user_id, name: r.name})"""),
    ("books", """
        UNWIND $rows AS r
        CREATE (b:Book {id: r.book_id, title: r.title, author: r.author,
                        year: toInteger(r.year), avg_rating: r.avg_rating})
        MERGE (a:Author {name: r.author})
        CREATE (b)-[:WRITTEN_BY]->(a)"""),
    ("book_genres", """
        UNWIND $rows AS r
        MATCH (b:Book {id: r.book_id})
        MERGE (g:Genre {name: r.genre})
        CREATE (b)-[:HAS_GENRE]->(g)"""),
    ("ratings", """
        UNWIND $rows AS r
        MATCH (u:User {id: r.user_id}), (b:Book {id: r.book_id})
        CREATE (u)-[:RATED {rating: r.rating}]->(b)"""),
    ("to_read", """
        UNWIND $rows AS r
        MATCH (u:User {id: r.user_id}), (b:Book {id: r.book_id})
        CREATE (u)-[:WANTS_TO_READ]->(b)"""),
    ("friendships", """
        UNWIND $rows AS r
        MATCH (a:User {id: r.user_a}), (b:User {id: r.user_b})
        CREATE (a)-[:FRIENDS_WITH]->(b)"""),
    ("copies", """
        UNWIND $rows AS r
        MATCH (b:Book {id: r.book_id})
        CREATE (:Copy {id: r.copy_id})-[:COPY_OF]->(b)"""),
    ("loans", """
        UNWIND $rows AS r
        MATCH (u:User {id: r.user_id}), (c:Copy {id: r.copy_id})
        CREATE (u)-[:BORROWED {date_from: r.date_from, date_to: r.date_to}]->(c)"""),
    ("reservations", """
        UNWIND $rows AS r
        MATCH (u:User {id: r.user_id}), (b:Book {id: r.book_id})
        CREATE (u)-[:RESERVED {date: r.date}]->(b)"""),
]


def records(df):
    """DataFrame -> lista słowników ze zwykłymi typami Pythona (NaN -> None)."""
    return json.loads(df.to_json(orient="records", force_ascii=False))


def run(driver, query, **params):
    return driver.execute_query(query, database_=NEO4J_DATABASE, **params)


def clear(driver):
    print("Czyszczę bazę...", end=" ", flush=True)
    while True:   # usuwamy paczkami, żeby nie zapchać pamięci jedną wielką transakcją
        n = run(driver, "MATCH (n) WITH n LIMIT 20000 DETACH DELETE n RETURN count(*) AS n").records[0]["n"]
        if n == 0:
            break
    print("ok")


def main():
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        driver.verify_connectivity()
        t0 = time.time()
        clear(driver)
        for c in CONSTRAINTS:
            run(driver, c)

        for name, query in STEPS:
            path = DATA / f"{name}.csv"
            if not path.exists():
                print(f"{name:13s} brak pliku - pomijam")
                continue
            rows = records(pd.read_csv(path))
            t = time.time()
            for i in range(0, len(rows), BATCH):
                run(driver, query, rows=rows[i:i + BATCH])
                print(f"\r{name:13s} {min(i + BATCH, len(rows)):>8,} / {len(rows):,}", end="", flush=True)
            print(f"   ({time.time() - t:.1f}s)")

        print(f"\nGotowe w {time.time() - t0:.0f}s. Zawartość bazy:")
        for r in run(driver, "MATCH (n) RETURN labels(n)[0] AS typ, count(*) AS ile ORDER BY ile DESC").records:
            print(f"  {r['typ']:8s} {r['ile']:>8,}")
        for r in run(driver, "MATCH ()-[r]->() RETURN type(r) AS typ, count(*) AS ile ORDER BY ile DESC").records:
            print(f"  {r['typ']:14s} {r['ile']:>8,}")


if __name__ == "__main__":
    main()
