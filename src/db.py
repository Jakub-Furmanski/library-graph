"""
Warstwa bazy danych Neo4j.

    read_neo4j_tables(driver)  - czyta graf z bazy jako te same tabele co CSV
                                 (dzięki temu reszta programu działa bez zmian)
    Neo4jLibrary               - biblioteka, która każdą operację od razu zapisuje w bazie
    open_library()             - łączy się z bazą i zwraca gotową bibliotekę

Podział pracy:
    Neo4j      - przechowuje dane (źródło prawdy), zapytania Cypher (np. "znajomi polecają")
    NetworkX   - kopia grafu w pamięci do cięższych algorytmów (PageRank, Jaccard, wizualizacje)
"""
from datetime import date

import pandas as pd
from neo4j import GraphDatabase, Result

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from graph_builder import EMPTY_RESERVATIONS, build_graph
from library import Library
from recommender import LIKE as LIKE_THRESHOLD

# Zapytania zwracające dokładnie takie kolumny, jakie mają pliki CSV
READ_QUERIES = {
    "users": "MATCH (u:User) RETURN u.id AS user_id, u.name AS name",
    "books": """MATCH (b:Book) RETURN b.id AS book_id, b.title AS title, b.author AS author,
                b.year AS year, b.avg_rating AS avg_rating""",
    "book_genres": "MATCH (b:Book)-[:HAS_GENRE]->(g:Genre) RETURN b.id AS book_id, g.name AS genre",
    "ratings": "MATCH (u:User)-[r:RATED]->(b:Book) RETURN u.id AS user_id, b.id AS book_id, r.rating AS rating",
    "to_read": "MATCH (u:User)-[:WANTS_TO_READ]->(b:Book) RETURN u.id AS user_id, b.id AS book_id",
    "friendships": "MATCH (a:User)-[:FRIENDS_WITH]->(b:User) RETURN a.id AS user_a, b.id AS user_b",
    "copies": "MATCH (c:Copy)-[:COPY_OF]->(b:Book) RETURN c.id AS copy_id, b.id AS book_id",
    "loans": """MATCH (u:User)-[l:BORROWED]->(c:Copy)
                RETURN u.id AS user_id, c.id AS copy_id, l.date_from AS date_from, l.date_to AS date_to""",
    "reservations": """MATCH (u:User)-[r:RESERVED]->(b:Book)
                       RETURN u.id AS user_id, b.id AS book_id, r.date AS date
                       ORDER BY r.created""",
}

# Strategia "znajomi polecają" policzona w całości przez bazę
FRIENDS_QUERY = """
MATCH (ja:User {id: $uid})-[:FRIENDS_WITH]-(f:User)-[r:RATED]->(k:Book)
WHERE r.rating >= $like
  AND NOT EXISTS { (ja)-[:RATED|WANTS_TO_READ]->(k) }
  AND NOT EXISTS { (ja)-[:BORROWED]->(:Copy)-[:COPY_OF]->(k) }
WITH k, count(f) AS fans, collect(f.name + ' (' + toString(r.rating) + '/5)') AS who
RETURN k.id AS book_id, fans, who[..3] AS who
ORDER BY fans DESC, k.title
LIMIT $limit
"""


def connect():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    driver.verify_connectivity()
    return driver


def read_neo4j_tables(driver):
    tables = {}
    for name, query in READ_QUERIES.items():
        df = driver.execute_query(query, database_=NEO4J_DATABASE,
                                  result_transformer_=Result.to_df)
        tables[name] = df
    if tables["reservations"].empty:
        tables["reservations"] = EMPTY_RESERVATIONS.copy()
    return tables


class Neo4jLibrary(Library):
    """
    Ta sama logika i reguły co Library (sprawdzanie limitów, kolejka rezerwacji),
    ale po każdej udanej operacji zmiana jest od razu zapisywana w Neo4j.
    """
    backend = "Neo4j"

    def __init__(self, driver):
        self.driver = driver
        tables = read_neo4j_tables(driver)
        super().__init__(G=build_graph(tables), tables=tables)

    def _write(self, query, **params):
        self.driver.execute_query(query, database_=NEO4J_DATABASE, **params)

    @staticmethod
    def _today():
        return date.today().isoformat()

    def borrow(self, user, book):
        copy_id = int(super().borrow(user, book))      # najpierw reguły, potem zapis
        self._write("""MATCH (u:User {id: $u}), (c:Copy {id: $c})
                       CREATE (u)-[:BORROWED {date_from: $d}]->(c)""",
                    u=self._uid(user), c=copy_id, d=self._today())
        return copy_id

    def return_book(self, user, book):
        uid, bid = self._uid(user), self._bid(book)
        act = self._active().merge(self.copies, on="copy_id")
        hit = act[(act.user_id == uid) & (act.book_id == bid)]
        nxt = super().return_book(user, book)            # rzuci LibraryError, jeśli nie ma czego oddać
        copy_id = int(hit.copy_id.iloc[0])
        self._write("""MATCH (:User {id: $u})-[l:BORROWED]->(:Copy {id: $c})
                       WHERE l.date_to IS NULL
                       SET l.date_to = $d""", u=uid, c=copy_id, d=self._today())
        if nxt is not None:                              # egzemplarz przechodzi do kolejki
            self._write("MATCH (:User {id: $n})-[r:RESERVED]->(:Book {id: $b}) DELETE r", n=nxt, b=bid)
            self._write("""MATCH (u:User {id: $n}), (c:Copy {id: $c})
                           CREATE (u)-[:BORROWED {date_from: $d}]->(c)""",
                        n=nxt, c=copy_id, d=self._today())
        return nxt

    def reserve(self, user, book):
        pos = super().reserve(user, book)
        self._write("""MATCH (u:User {id: $u}), (b:Book {id: $b})
                       CREATE (u)-[:RESERVED {date: $d, created: datetime()}]->(b)""",
                    u=self._uid(user), b=self._bid(book), d=self._today())
        return pos

    def rate(self, user, book, rating):
        super().rate(user, book, rating)
        self._write("""MATCH (u:User {id: $u}), (b:Book {id: $b})
                       MERGE (u)-[r:RATED]->(b)
                       SET r.rating = $r""", u=self._uid(user), b=self._bid(book), r=int(rating))

    def save(self):
        pass   # w trybie Neo4j wszystko zapisuje się od razu

    def friends_cypher(self, user, limit=10):
        """Rekomendacje od znajomych policzone zapytaniem Cypher (format jak w recommender.py)."""
        recs = self.driver.execute_query(
            FRIENDS_QUERY, uid=self._uid(user), like=LIKE_THRESHOLD, limit=limit,
            database_=NEO4J_DATABASE).records
        return [(f"b:{r['book_id']}",
                 (r["fans"], f"znajomi polecają (Cypher): {', '.join(r['who'])}"
                  + (f" i {r['fans'] - 3} innych" if r["fans"] > 3 else "")))
                for r in recs]


class DatabaseUnavailable(Exception):
    """Nie da się połączyć z Neo4j albo baza jest pusta."""


def open_library():
    """Neo4j to jedyne źródło danych aplikacji - bez bazy aplikacja nie startuje."""
    try:
        driver = connect()
    except Exception as e:
        raise DatabaseUnavailable(
            f"Nie mogę połączyć się z Neo4j pod adresem {NEO4J_URI} ({type(e).__name__}). "
            "Uruchom instancję w Neo4j Desktop (status RUNNING) i sprawdź hasło w src/config.py.") from e
    n = driver.execute_query("MATCH (u:User) RETURN count(u) AS n", database_=NEO4J_DATABASE).records[0]["n"]
    if n == 0:
        raise DatabaseUnavailable("Baza Neo4j jest pusta. Wgraj dane poleceniem: python src/neo4j_import.py")
    return Neo4jLibrary(driver)
