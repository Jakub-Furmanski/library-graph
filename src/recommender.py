"""
Krok 3: silnik rekomendacji.

Każda strategia zwraca słownik  {book_node: (score, wyjaśnienie)}.
    by_content        - autorzy i gatunki z książek, które użytkownik lubi
    by_similar_users  - co lubią ludzie o podobnym guście (Jaccard)
    by_friends        - co lubią znajomi (ważone podobieństwem gustu)
    by_pagerank       - Personalized PageRank: "spacer" po grafie od użytkownika
    hybrid            - ważona suma powyższych + filtr dostępności

Uruchomienie (demo):  python src/recommender.py [user_id]
"""
import sys
import time
from collections import Counter, defaultdict

import networkx as nx

from graph_builder import load_graph

LIKE = 4  # ocena >= 4 = "lubi"

HYBRID_WEIGHTS = {
    "content": 0.25,
    "similar_users": 0.25,
    "friends": 0.30,
    "pagerank": 0.20,
}


# ---------------- pomocnicze ----------------

def neighbors_of_type(G, node, t):
    return [n for n in G.neighbors(node) if G.nodes[n]["type"] == t]


def liked_books(G, user):
    return {n for n in G.neighbors(user)
            if G.nodes[n]["type"] == "book" and (G[user][n].get("rating") or 0) >= LIKE}


def known_books(G, user):
    """Wszystko, co użytkownik już ocenił, wypożyczył albo ma na liście 'chcę przeczytać'."""
    return set(neighbors_of_type(G, user, "book"))


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def title(G, book):
    return G.nodes[book]["title"]


def name(G, user):
    return G.nodes[user]["name"]


def top(scores, k):
    return sorted(scores.items(), key=lambda x: (-x[1][0], x[0]))[:k]


# ---------------- strategie ----------------

def by_content(G, user):
    liked = liked_books(G, user)
    known = known_books(G, user)
    genre_pref, author_pref = Counter(), Counter()
    for bk in liked:
        for gn in neighbors_of_type(G, bk, "genre"):
            genre_pref[gn] += 1
        for an in neighbors_of_type(G, bk, "author"):
            author_pref[an] += 1
    if not liked:
        return {}
    n = len(liked)

    scores = {}
    # kandydaci: książki tych samych autorów i z ulubionych gatunków
    candidates = set()
    for an in author_pref:
        candidates.update(neighbors_of_type(G, an, "book"))
    for gn, _ in genre_pref.most_common(5):
        candidates.update(neighbors_of_type(G, gn, "book"))

    for bk in candidates - known:
        g_score = sum(genre_pref[gn] / n for gn in neighbors_of_type(G, bk, "genre"))
        authors = neighbors_of_type(G, bk, "author")
        a_score = sum(author_pref[an] for an in authors)
        score = g_score + 0.5 * a_score + 0.1 * G.nodes[bk]["avg_rating"]
        if a_score:
            why = f"lubisz innych książek autora: {G.nodes[authors[0]]['name']}"
        else:
            gs = [G.nodes[gn]["name"] for gn in neighbors_of_type(G, bk, "genre") if gn in genre_pref]
            why = "pasuje do twoich gatunków: " + ", ".join(gs[:3])
        scores[bk] = (score, why)
    return scores


def similar_users(G, user, k=30):
    """Użytkownicy, z którymi dzielimy polubione książki (ścieżka user-book-user)."""
    liked = liked_books(G, user)
    others = {o for bk in liked for o in neighbors_of_type(G, bk, "user") if o != user}
    sims = [(o, jaccard(liked, liked_books(G, o))) for o in others]
    return sorted(sims, key=lambda x: (-x[1], x[0]))[:k]   # remis -> po id, żeby wynik był powtarzalny


def by_similar_users(G, user):
    known = known_books(G, user)
    acc = defaultdict(float)
    who = defaultdict(int)
    for other, sim in similar_users(G, user):
        for bk in liked_books(G, other) - known:
            acc[bk] += sim * (G[other][bk]["rating"] - LIKE + 1)   # 5/5 liczy się bardziej niż 4/5
            who[bk] += 1
    return {bk: (s, f"lubi to {who[bk]} osób o podobnym guście") for bk, s in acc.items()}


def by_friends(G, user):
    known = known_books(G, user)
    liked = liked_books(G, user)
    acc = defaultdict(float)
    who = defaultdict(list)
    for fr in neighbors_of_type(G, user, "user"):
        sim = jaccard(liked, liked_books(G, fr))
        for bk in liked_books(G, fr) - known:
            acc[bk] += 0.5 + sim          # każdy znajomy się liczy, podobny gust bardziej
            who[bk].append((sim, name(G, fr), G[fr][bk]["rating"]))
    out = {}
    for bk, s in acc.items():
        best = sorted(who[bk], reverse=True)[:3]
        names = ", ".join(f"{n} ({r}/5)" for _, n, r in best)
        extra = f" i {len(who[bk]) - 3} innych" if len(who[bk]) > 3 else ""
        out[bk] = (s, f"znajomi polecają: {names}{extra}")
    return out


def by_pagerank(G, user):
    """
    Personalized PageRank: losowy spacer po grafie, który co jakiś czas wraca do
    użytkownika. Książki, na które spacer trafia najczęściej, są najbliżej jego gustu
    (przez znajomych, podobnych ludzi, autorów i gatunki naraz).
    """
    known = known_books(G, user)
    # alpha=0.6: spacer częściej wraca do użytkownika, więc zostaje "w okolicy" jego gustu.
    # tol musi być mały: NetworkX mnoży go przez liczbę węzłów (13k), inaczej wynik jest niedoliczony.
    pr = nx.pagerank(G, alpha=0.6, personalization={user: 1.0}, weight="weight", tol=1e-8)
    # Korekta popularności: bez niej PageRank poleca wszystkim Harry'ego Pottera,
    # bo do bestsellerów prowadzi najwięcej krawędzi. Dzielimy przez pierwiastek stopnia.
    return {n: (s / G.degree(n) ** 0.5, "blisko twojego gustu w grafie (PageRank)")
            for n, s in pr.items()
            if G.nodes[n]["type"] == "book" and n not in known}


def popular(G, user=None):
    """Cold start: najwyżej oceniane popularne książki (dla nowego użytkownika bez ocen)."""
    known = known_books(G, user) if user else set()
    out = {}
    for n, d in G.nodes(data=True):
        if d["type"] == "book" and n not in known:
            readers = len(neighbors_of_type(G, n, "user"))
            out[n] = (d["avg_rating"] * readers ** 0.5, f"popularna: {readers} czytelników")
    return out


STRATEGIES = {
    "content": by_content,
    "similar_users": by_similar_users,
    "friends": by_friends,
    "pagerank": by_pagerank,
}


def hybrid(G, user, k=10, only_available=True, weights=HYBRID_WEIGHTS):
    if not liked_books(G, user):
        res = popular(G, user)
    else:
        parts = {name: fn(G, user) for name, fn in STRATEGIES.items()}
        total = defaultdict(float)
        best_why = {}
        for sname, scores in parts.items():
            if not scores:
                continue
            mx = max(s for s, _ in scores.values())
            for bk, (s, why) in scores.items():
                contrib = weights[sname] * s / mx            # normalizacja do 0-1
                total[bk] += contrib
                if bk not in best_why or contrib > best_why[bk][0]:
                    best_why[bk] = (contrib, why)          # wyjaśnienie od najsilniejszej strategii
        res = {bk: (s, best_why[bk][1]) for bk, s in total.items()}

    if only_available:
        res = {bk: v for bk, v in res.items() if G.nodes[bk]["available"] > 0}
    return top(res, k)


# ---------------- demo ----------------

def demo(G, user):
    liked = liked_books(G, user)
    print(f"=== {name(G, user)} ===")
    print(f"Polubione książki: {len(liked)}, znajomi: {len(neighbors_of_type(G, user, 'user'))}")
    for bk in sorted(liked)[:5]:
        print(f"  ♥ {title(G, bk)}")

    for sname, fn in STRATEGIES.items():
        t = time.time()
        res = top(fn(G, user), 5)
        print(f"\n--- {sname} ({time.time() - t:.2f}s) ---")
        for bk, (s, why) in res:
            print(f"  {title(G, bk)[:55]:55s} | {why}")

    t = time.time()
    res = hybrid(G, user)
    print(f"\n=== HYBRYDA, tylko dostępne ({time.time() - t:.2f}s) ===")
    for i, (bk, (s, why)) in enumerate(res, 1):
        print(f"{i:2d}. {title(G, bk)[:55]:55s} | {why}")


if __name__ == "__main__":
    G = load_graph()
    users = sorted(n for n, t in G.nodes(data="type") if t == "user")
    user = f"u:{sys.argv[1]}" if len(sys.argv) > 1 else users[0]
    demo(G, user)
