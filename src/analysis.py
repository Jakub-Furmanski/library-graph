"""
Analiza danych biblioteki (zakładka 📊 Analiza).

Sekcje 1-3 liczy baza Neo4j (zapytania Cypher poniżej - w aplikacji można je podejrzeć).
Sekcja 4 (społeczności) - algorytm Louvain z Neo4j Graph Data Science.
Sekcja 4 (podobieństwo gustu znajomych) i 5 (ewaluacja) - Python na grafie NetworkX.
"""
import random
from collections import Counter

import pandas as pd
from neo4j import Result

from config import NEO4J_DATABASE
from recommender import jaccard, liked_books, neighbors_of_type

# ---------------- zapytania Cypher ----------------

Q_OVERVIEW = """
RETURN COUNT { (:User) } AS uzytkownicy,
       COUNT { (:Book) } AS ksiazki,
       COUNT { ()-[:RATED]->() } AS oceny,
       COUNT { (:Copy) } AS egzemplarze,
       COUNT { ()-[l:BORROWED]->() WHERE l.date_to IS NULL } AS wypozyczone_teraz,
       COUNT { ()-[:RESERVED]->() } AS rezerwacje
"""

Q_RATINGS = """
MATCH (:User)-[r:RATED]->(:Book)
RETURN r.rating AS ocena, count(*) AS liczba
ORDER BY ocena
"""

Q_GENRES = """
MATCH (g:Genre)<-[:HAS_GENRE]-(:Book)<-[r:RATED]-(:User)
RETURN g.name AS gatunek, count(r) AS ocen, round(avg(r.rating), 2) AS srednia_ocena
ORDER BY ocen DESC
"""

Q_AUTHORS = """
MATCH (a:Author)<-[:WRITTEN_BY]-(:Book)<-[r:RATED]-(:User)
RETURN a.name AS autor, count(r) AS ocen, round(avg(r.rating), 2) AS srednia_ocena
ORDER BY ocen DESC
LIMIT 10
"""

Q_MOST_BORROWED = """
MATCH (:User)-[:BORROWED]->(:Copy)-[:COPY_OF]->(b:Book)
RETURN b.title AS ksiazka, b.author AS autor, count(*) AS wypozyczen
ORDER BY wypozyczen DESC
LIMIT 10
"""

Q_SHORTAGES = """
MATCH (b:Book)
WITH b,
     COUNT { (:Copy)-[:COPY_OF]->(b) } AS egzemplarze,
     COUNT { (:User)-[l:BORROWED]->(:Copy)-[:COPY_OF]->(b) WHERE l.date_to IS NULL } AS wypozyczone,
     COUNT { (:User)-[:RESERVED]->(b) } AS w_kolejce,
     COUNT { (:User)-[:WANTS_TO_READ]->(b) } AS chce_przeczytac
WHERE egzemplarze > 0 AND wypozyczone >= egzemplarze
RETURN b.title AS ksiazka, egzemplarze, wypozyczone, w_kolejce, chce_przeczytac
ORDER BY w_kolejce DESC, chce_przeczytac DESC
LIMIT 15
"""

Q_GENRE_DEMAND = """
MATCH (g:Genre)<-[:HAS_GENRE]-(b:Book)
WITH g, b,
     COUNT { (:Copy)-[:COPY_OF]->(b) } AS egz,
     COUNT { (:User)-[l:BORROWED]->(:Copy)-[:COPY_OF]->(b) WHERE l.date_to IS NULL } AS wyp,
     COUNT { (:User)-[:WANTS_TO_READ]->(b) } AS chce
WITH g.name AS gatunek, sum(egz) AS egzemplarze, sum(wyp) AS wypozyczone, sum(chce) AS chce_przeczytac
WHERE egzemplarze > 0
RETURN gatunek, egzemplarze, wypozyczone,
       round(100.0 * wypozyczone / egzemplarze, 1) AS oblozenie_proc,
       chce_przeczytac,
       round(1.0 * chce_przeczytac / egzemplarze, 2) AS popyt_na_egzemplarz
ORDER BY popyt_na_egzemplarz DESC
"""

Q_FRIEND_DEGREE = """
MATCH (u:User)
RETURN u.name AS uzytkownik, COUNT { (u)-[:FRIENDS_WITH]-() } AS znajomych
ORDER BY znajomych DESC
"""

# Louvain w Graph Data Science: projekcja grafu znajomości -> społeczności -> sprzątanie
Q_GDS_DROP = "CALL gds.graph.drop('znajomi', false) YIELD graphName RETURN graphName"
Q_GDS_PROJECT = """
CALL gds.graph.project('znajomi', 'User', {FRIENDS_WITH: {orientation: 'UNDIRECTED'}})
YIELD nodeCount, relationshipCount
RETURN nodeCount, relationshipCount
"""
Q_GDS_LOUVAIN = """
CALL gds.louvain.stream('znajomi', {concurrency: 1})
YIELD nodeId, communityId
RETURN gds.util.asNode(nodeId).id AS user_id, communityId AS spolecznosc
"""


def cypher_df(driver, query):
    return driver.execute_query(query, database_=NEO4J_DATABASE, result_transformer_=Result.to_df)


# ---------------- społeczności ----------------

def communities(driver, G):
    """
    Zwraca (DataFrame user_id -> spolecznosc, skąd policzone).
    Najpierw Louvain w Neo4j GDS; gdyby pluginu nie było - ten sam algorytm w NetworkX.
    """
    try:
        cypher_df(driver, Q_GDS_DROP)
        cypher_df(driver, Q_GDS_PROJECT)
        df = cypher_df(driver, Q_GDS_LOUVAIN)
        cypher_df(driver, Q_GDS_DROP)
        return df, "Neo4j Graph Data Science (Louvain)"
    except Exception as e:
        try:
            cypher_df(driver, Q_GDS_DROP)        # sprzątamy projekcję, nawet jeśli coś poszło nie tak
        except Exception:
            pass
        error = str(e).split("\n")[0][:200]
        import networkx as nx
        F = G.subgraph(n for n, t in G.nodes(data="type") if t == "user")
        F = nx.Graph((a, b) for a, b, d in F.edges(data=True) if d["type"] == "friend")
        comms = nx.community.louvain_communities(F, seed=42)
        rows = [(int(n[2:]), i) for i, c in enumerate(comms) for n in c]
        return (pd.DataFrame(rows, columns=["user_id", "spolecznosc"]),
                f"NetworkX (Louvain) - GDS zwrócił błąd: {error}")


def community_profiles(G, comm_df, top=8):
    """
    Dla każdej społeczności: liczebność i gatunki, które lubi WYRAŹNIEJ niż ogół
    (lift = udział gatunku w społeczności / udział gatunku u wszystkich).
    """
    def genre_counts(users):
        c = Counter()
        for un in users:
            for bk in liked_books(G, un):
                c.update(neighbors_of_type(G, bk, "genre"))
        return c

    all_users = [f"u:{u}" for u in comm_df.user_id]
    total = genre_counts(all_users)
    total_sum = sum(total.values())

    rows = []
    for cid, grp in comm_df.groupby("spolecznosc"):
        users = [f"u:{u}" for u in grp.user_id]
        c = genre_counts(users)
        s = sum(c.values()) or 1
        lifts = {g: (c[g] / s) / (total[g] / total_sum) for g in c if c[g] / s >= 0.02}
        best = sorted(lifts.items(), key=lambda x: -x[1])[:3]
        rows.append({
            "spolecznosc": int(cid),
            "czytelnikow": len(users),
            "wyroznik": ", ".join(f"{G.nodes[g]['name']} (×{l:.1f})" for g, l in best),
            "najczesciej_czytane": ", ".join(G.nodes[g]["name"] for g, _ in c.most_common(3)),
        })
    df = pd.DataFrame(rows).sort_values("czytelnikow", ascending=False).head(top)
    df.insert(0, "klub", [f"Klub {i}" for i in range(1, len(df) + 1)])
    return df.drop(columns="spolecznosc")


# ---------------- podobieństwo gustu znajomych ----------------

def friend_similarity(G, n_random=20000, seed=42):
    """Średnie podobieństwo (Jaccard ulubionych książek): pary znajomych vs losowe pary."""
    users = sorted(n for n, t in G.nodes(data="type") if t == "user")
    liked = {u: liked_books(G, u) for u in users}
    friend_pairs = [(a, b) for a, b, d in G.edges(data=True) if d["type"] == "friend"]
    rng = random.Random(seed)
    random_pairs = [tuple(rng.sample(users, 2)) for _ in range(n_random)]
    f = [jaccard(liked[a], liked[b]) for a, b in friend_pairs]
    r = [jaccard(liked[a], liked[b]) for a, b in random_pairs]
    return pd.DataFrame({
        "pary": ["znajomi", "losowe osoby"],
        "srednie_podobienstwo": [sum(f) / len(f), sum(r) / len(r)],
        "liczba_par": [len(f), len(r)],
    })
