"""
Krok 2: budowa grafu biblioteki w NetworkX.

Węzły (atrybut "type"):
    u:<id>    user    - name
    b:<id>    book    - title, author, year, avg_rating, copies, available
    a:<nazwa> author
    g:<nazwa> genre

Krawędzie (atrybut "type" + "weight" dla algorytmów):
    user  - book    "interacted"  rating (lub None), to_read, borrowed
    user  - user    "friend"
    book  - author  "written_by"
    book  - genre   "has_genre"

Uruchomienie:  python src/graph_builder.py
Użycie w innych plikach:  from graph_builder import load_graph
"""
import pickle
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
GRAPH_FILE = DATA / "graph.pkl"

# Jak "mocno" krawędź łączy węzły (używane np. przez PageRank).
# Niska ocena = słabe połączenie: ktoś przeczytał, ale nie polubił.
RATING_WEIGHT = {1: 0.1, 2: 0.2, 3: 0.5, 4: 1.0, 5: 1.5}
TO_READ_WEIGHT = 0.6
BORROW_BONUS = 0.3
FRIEND_WEIGHT = 1.0
AUTHOR_WEIGHT = 1.0
GENRE_WEIGHT = 0.5


def u(i): return f"u:{i}"
def b(i): return f"b:{i}"
def a(name): return f"a:{name}"
def g(name): return f"g:{name}"


TABLES = ["users", "books", "book_genres", "ratings", "to_read",
          "friendships", "copies", "loans", "reservations"]
EMPTY_RESERVATIONS = pd.DataFrame(columns=["user_id", "book_id", "date"])


def read_csv_tables():
    """Wszystkie tabele z plików CSV. (Te same tabele potrafi zwrócić db.read_neo4j_tables.)"""
    tables = {}
    for name in TABLES:
        path = DATA / f"{name}.csv"
        tables[name] = pd.read_csv(path) if path.exists() else EMPTY_RESERVATIONS.copy()
    return tables


def build_graph(tables=None):
    """Buduje graf NetworkX z tabel (domyślnie z CSV, w trybie Neo4j - z bazy)."""
    t = tables if tables is not None else read_csv_tables()
    users, books, genres = t["users"], t["books"], t["book_genres"]
    ratings, to_read, friends = t["ratings"], t["to_read"], t["friendships"]
    copies, loans = t["copies"], t["loans"]

    G = nx.Graph()

    # --- dostępność egzemplarzy (liczona z wypożyczeń) ---
    total = copies.groupby("book_id").size()
    active = loans[loans.date_to.isna()].merge(copies, on="copy_id")
    on_loan = active.groupby("book_id").size()

    # --- węzły ---
    for r in users.itertuples():
        G.add_node(u(r.user_id), type="user", name=r.name)

    for r in books.itertuples():
        n_total = int(total.get(r.book_id, 0))
        G.add_node(b(r.book_id), type="book", title=r.title, author=r.author,
                   year=None if pd.isna(r.year) else int(r.year),
                   avg_rating=float(r.avg_rating),
                   copies=n_total, available=n_total - int(on_loan.get(r.book_id, 0)))
        G.add_node(a(r.author), type="author", name=r.author)
        G.add_edge(b(r.book_id), a(r.author), type="written_by", weight=AUTHOR_WEIGHT)

    for r in genres.itertuples():
        G.add_node(g(r.genre), type="genre", name=r.genre)
        G.add_edge(b(r.book_id), g(r.genre), type="has_genre", weight=GENRE_WEIGHT)

    # --- użytkownik - książka: jedna krawędź łączy ocenę, "chcę przeczytać" i wypożyczenia ---
    for r in ratings.itertuples():
        G.add_edge(u(r.user_id), b(r.book_id), type="interacted", rating=int(r.rating),
                   to_read=False, borrowed=False, weight=RATING_WEIGHT[r.rating])

    for r in to_read.itertuples():
        G.add_edge(u(r.user_id), b(r.book_id), type="interacted", rating=None,
                   to_read=True, borrowed=False, weight=TO_READ_WEIGHT)

    loans_b = loans.merge(copies, on="copy_id")
    for r in loans_b.itertuples():
        un, bn = u(r.user_id), b(r.book_id)
        if G.has_edge(un, bn):
            e = G[un][bn]
            if not e["borrowed"]:
                e["borrowed"] = True
                e["weight"] += BORROW_BONUS
        else:
            G.add_edge(un, bn, type="interacted", rating=None, to_read=False,
                       borrowed=True, weight=TO_READ_WEIGHT + BORROW_BONUS)

    # --- znajomi ---
    for r in friends.itertuples():
        G.add_edge(u(r.user_a), u(r.user_b), type="friend", weight=FRIEND_WEIGHT)

    return G


def print_stats(G):
    print(f"Węzły:     {G.number_of_nodes():>9,}")
    print(f"Krawędzie: {G.number_of_edges():>9,}")
    print(f"Gęstość:   {nx.density(G):.6f}")
    comps = list(nx.connected_components(G))
    print(f"Spójne składowe: {len(comps)} (największa: {max(map(len, comps)):,} węzłów)")

    print("\nWęzły wg typu:")
    for t, c in Counter(nx.get_node_attributes(G, "type").values()).most_common():
        print(f"  {t:8s} {c:>7,}")
    print("Krawędzie wg typu:")
    for t, c in Counter(nx.get_edge_attributes(G, "type").values()).most_common():
        print(f"  {t:11s} {c:>7,}")

    print("\nŚredni stopień wg typu węzła:")
    by_type = {}
    for n, d in G.degree():
        by_type.setdefault(G.nodes[n]["type"], []).append(d)
    for t, ds in by_type.items():
        print(f"  {t:8s} śr. {sum(ds) / len(ds):7.1f}   max {max(ds):,}")

    books = [(n, G.degree(n)) for n, t in G.nodes(data="type") if t == "book"]
    print("\nNajbardziej połączone książki:")
    for n, d in sorted(books, key=lambda x: -x[1])[:5]:
        print(f"  {d:4d}  {G.nodes[n]['title']}")


def save_graph(G):
    with open(GRAPH_FILE, "wb") as f:
        pickle.dump(G, f)
    print(f"\nZapisano: {GRAPH_FILE}")


def load_graph():
    """Wczytuje gotowy graf (szybko). Jeśli go nie ma, buduje od nowa."""
    if GRAPH_FILE.exists():
        with open(GRAPH_FILE, "rb") as f:
            return pickle.load(f)
    G = build_graph()
    save_graph(G)
    return G


if __name__ == "__main__":
    G = build_graph()
    print_stats(G)
    save_graph(G)
