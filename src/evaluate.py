"""
Ewaluacja rekomendacji (offline, metoda "leave-out").

Dla losowej grupy użytkowników:
  1. ukrywamy ~20% książek, które ocenili na 4-5 (usuwamy te krawędzie z grafu),
  2. każda strategia generuje top-10 rekomendacji,
  3. sprawdzamy, ile ukrytych książek trafiło do top-10,
  4. przywracamy krawędzie.

Metryki:
  precision@10 - jaka część z 10 poleconych to książki, które naprawdę lubi
  recall@10    - jaką część ukrytych książek system "odgadł"
  hit rate     - u ilu osób trafiła przynajmniej jedna

Punkt odniesienia: "popularne" - wszystkim to samo, najpopularniejsze książki.
Jeśli strategia nie bije popularnych, to nie personalizuje.

Uruchomienie:  python src/evaluate.py   (wynik -> data/processed/evaluation.csv)
"""
import random
import time

import pandas as pd

from graph_builder import DATA, load_graph
from recommender import STRATEGIES, hybrid, liked_books, popular, top

EVAL_FILE = DATA / "evaluation.csv"
K = 10
HIDE = 0.2
N_USERS = 100
SEED = 42

NAMES = {
    "popular": "Popularne",
    "content": "Podobne książki",
    "similar_users": "Podobni ludzie",
    "friends": "Znajomi",
    "pagerank": "PageRank",
    "hybrid": "Hybryda",
}


def recommend(G, user, name):
    if name == "hybrid":
        return [b for b, _ in hybrid(G, user, k=K, only_available=False)]
    fn = popular if name == "popular" else STRATEGIES[name]
    return [b for b, _ in top(fn(G, user), K)]


def evaluate(G, n_users=N_USERS, progress=None):
    rng = random.Random(SEED)
    users = sorted(n for n, t in G.nodes(data="type") if t == "user" and len(liked_books(G, n)) >= 10)
    sample = rng.sample(users, min(n_users, len(users)))
    stats = {name: {"precision": 0.0, "recall": 0.0, "hits": 0} for name in NAMES}

    for i, user in enumerate(sample):
        liked = sorted(liked_books(G, user))
        hidden = rng.sample(liked, max(1, int(len(liked) * HIDE)))
        saved = [(user, b, dict(G[user][b])) for b in hidden]
        G.remove_edges_from([(user, b) for b in hidden])
        try:
            for name in NAMES:
                recs = recommend(G, user, name)
                hit = len(set(recs) & set(hidden))
                stats[name]["precision"] += hit / K
                stats[name]["recall"] += hit / len(hidden)
                stats[name]["hits"] += hit > 0
        finally:
            for u, b, d in saved:          # graf zawsze wraca do stanu sprzed testu
                G.add_edge(u, b, **d)
        if progress:
            progress(i + 1, len(sample))

    n = len(sample)
    return pd.DataFrame([{
        "strategia": NAMES[name],
        "precision@10": round(s["precision"] / n, 4),
        "recall@10": round(s["recall"] / n, 4),
        "hit_rate": round(s["hits"] / n, 3),
        "uzytkownikow": n,
    } for name, s in stats.items()])


if __name__ == "__main__":
    G = load_graph()
    t = time.time()
    df = evaluate(G, progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True))
    print(f"   ({time.time() - t:.0f}s)\n")
    print(df.to_string(index=False))
    df.to_csv(EVAL_FILE, index=False)
    print(f"\nZapisano: {EVAL_FILE}")
