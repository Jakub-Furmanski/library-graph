"""
Test połączenia z Neo4j.

Uruchomienie:  python src/check_neo4j.py
"""
from neo4j import GraphDatabase

from config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

print(f"Łączę z {NEO4J_URI} jako {NEO4J_USER}...")
try:
    with GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD)) as driver:
        driver.verify_connectivity()
        info = driver.execute_query(
            "CALL dbms.components() YIELD name, versions RETURN name, versions[0] AS v",
            database_=NEO4J_DATABASE).records[0]
        print(f"OK: {info['name']} {info['v']}")

        for name, query in [("APOC", "RETURN apoc.version() AS v"),
                            ("Graph Data Science", "RETURN gds.version() AS v")]:
            try:
                v = driver.execute_query(query, database_=NEO4J_DATABASE).records[0]["v"]
                print(f"OK: {name} {v}")
            except Exception:
                print(f"BRAK: {name} - sprawdź, czy plugin jest zainstalowany i zrestartuj instancję")

        n = driver.execute_query("MATCH (n) RETURN count(n) AS n",
                                 database_=NEO4J_DATABASE).records[0]["n"]
        print(f"Węzłów w bazie: {n}")
except Exception as e:
    print(f"\nBŁĄD: {type(e).__name__}: {e}")
    print("\nSprawdź: czy instancja w Neo4j Desktop jest RUNNING, "
          "czy hasło w src/config.py jest takie, jak ustawiłeś.")
