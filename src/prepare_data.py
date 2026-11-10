"""
Krok 1: przygotowanie danych.

Wejście:  data/raw/  (pliki z goodbooks-10k: books.csv, ratings.csv,
                      book_tags.csv, tags.csv, to_read.csv)
Wyjście:  data/processed/
    users.csv        user_id, name
    books.csv        book_id, title, author, year, avg_rating, image_url
    book_genres.csv  book_id, genre
    ratings.csv      user_id, book_id, rating
    to_read.csv      user_id, book_id
    friendships.csv  user_a, user_b          (WYGENEROWANE)
    copies.csv       copy_id, book_id         (WYGENEROWANE)
    loans.csv        user_id, copy_id, date_from, date_to (puste = aktywne)  (WYGENEROWANE)

Uruchomienie:  python src/prepare_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

# ---------------- PARAMETRY ----------------
N_USERS = 2000            # ilu użytkowników bierzemy do projektu
MIN_BOOK_RATINGS = 5      # książka musi mieć tyle ocen w podzbiorze
LIKE_THRESHOLD = 4        # ocena >= 4 = "lubi"
FRIENDS_MIN, FRIENDS_MAX = 5, 15
SIMILAR_SHARE = 0.7       # 70% znajomych z podobnym gustem, 30% losowo
SIMILAR_POOL = 50         # znajomych "podobnych" losujemy z top-50 najpodobniejszych
GENRES_PER_BOOK = 3
SEED = 42

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
rng = np.random.default_rng(SEED)

# Tagi z Goodreads są brudne ("to-read", "owned", "kindle"...).
# Zostawiamy tylko prawdziwe gatunki i sklejamy synonimy.
GENRE_MAP = {
    "fantasy": "fantasy", "urban-fantasy": "fantasy", "magic": "fantasy",
    "sci-fi-fantasy": "fantasy", "fantasy-sci-fi": "fantasy",
    "science-fiction": "science fiction", "sci-fi": "science fiction", "scifi": "science fiction",
    "romance": "romance", "contemporary-romance": "romance", "chick-lit": "romance",
    "historical-romance": "romance", "paranormal-romance": "romance", "new-adult": "romance",
    "young-adult": "young adult", "ya": "young adult", "teen": "young adult", "ya-fiction": "young adult",
    "classics": "classics", "classic": "classics", "1001-books": "classics",
    "mystery": "mystery", "mysteries": "mystery", "crime": "mystery", "mystery-thriller": "mystery",
    "thriller": "thriller", "suspense": "thriller",
    "horror": "horror",
    "paranormal": "paranormal", "supernatural": "paranormal", "vampires": "paranormal", "vampire": "paranormal",
    "historical-fiction": "historical fiction", "historical": "historical fiction",
    "dystopian": "dystopia", "dystopia": "dystopia",
    "non-fiction": "non-fiction", "nonfiction": "non-fiction",
    "history": "history", "biography": "biography", "memoir": "biography",
    "philosophy": "philosophy", "psychology": "psychology", "science": "science",
    "childrens": "children", "children": "children", "children-s": "children",
    "children-s-books": "children", "childrens-books": "children", "picture-books": "children",
    "kids": "children", "middle-grade": "children",
    "graphic-novels": "comics", "graphic-novel": "comics", "comics": "comics", "manga": "comics",
    "humor": "humor", "adventure": "adventure", "poetry": "poetry", "plays": "drama", "drama": "drama",
    "mythology": "mythology", "short-stories": "short stories",
    "literary-fiction": "literary fiction", "contemporary": "contemporary", "contemporary-fiction": "contemporary",
}

FIRST_NAMES = ["Ania", "Kuba", "Ola", "Marek", "Kasia", "Tomek", "Zosia", "Piotr", "Magda", "Bartek",
               "Julia", "Michał", "Natalia", "Paweł", "Ewa", "Krzysiek", "Asia", "Wojtek", "Monika", "Adam"]


def load_raw():
    books = pd.read_csv(RAW / "books.csv")
    ratings = pd.read_csv(RAW / "ratings.csv")
    tags = pd.read_csv(RAW / "tags.csv")
    book_tags = pd.read_csv(RAW / "book_tags.csv")
    to_read = pd.read_csv(RAW / "to_read.csv")
    return books, ratings, tags, book_tags, to_read


def sample_users(ratings):
    """Losowy (powtarzalny) podzbiór użytkowników + książki, które mają dość ocen."""
    users = rng.choice(ratings.user_id.unique(), size=N_USERS, replace=False)
    r = ratings[ratings.user_id.isin(users)].drop_duplicates(["user_id", "book_id"])
    counts = r.book_id.value_counts()
    r = r[r.book_id.isin(counts[counts >= MIN_BOOK_RATINGS].index)]
    return r


def build_books(books, keep_ids):
    b = books[books.book_id.isin(keep_ids)].copy()
    b["author"] = b.authors.str.split(",").str[0].str.strip()   # tylko główny autor
    b["year"] = b.original_publication_year.astype("Int64")
    out = b[["book_id", "title", "author", "year", "average_rating", "image_url"]]
    return out.rename(columns={"average_rating": "avg_rating"})


def build_genres(books, tags, book_tags, keep_ids):
    # book_tags używa goodreads_book_id, więc mapujemy na nasze book_id
    id_map = books.set_index("goodreads_book_id").book_id
    bt = book_tags.merge(tags, on="tag_id")
    bt["genre"] = bt.tag_name.map(GENRE_MAP)
    bt = bt.dropna(subset=["genre"])
    bt["book_id"] = bt.goodreads_book_id.map(id_map)
    bt = bt[bt.book_id.isin(keep_ids)]
    g = bt.groupby(["book_id", "genre"])["count"].sum().reset_index()
    g = g.sort_values(["book_id", "count"], ascending=[True, False])
    g = g.groupby("book_id").head(GENRES_PER_BOOK)
    return g[["book_id", "genre"]].astype({"book_id": int})


def generate_friendships(ratings):
    """
    Dataset nie ma znajomych, więc je generujemy:
    - ~70% znajomych to osoby o podobnym guście (Jaccard na polubionych książkach),
    - ~30% to osoby losowe (w życiu nie przyjaźnimy się tylko z "klonami").
    """
    liked = ratings[ratings.rating >= LIKE_THRESHOLD]
    users = np.sort(ratings.user_id.unique())
    u_idx = {u: i for i, u in enumerate(users)}
    b_idx = {b: i for i, b in enumerate(liked.book_id.unique())}
    m = sparse.csr_matrix(
        (np.ones(len(liked), dtype=np.float32),
         (liked.user_id.map(u_idx), liked.book_id.map(b_idx))),
        shape=(len(users), len(b_idx)),
    )
    inter = (m @ m.T).toarray()                     # część wspólna
    sizes = np.asarray(m.sum(axis=1)).ravel()
    union = sizes[:, None] + sizes[None, :] - inter
    jacc = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    np.fill_diagonal(jacc, -1)

    edges = set()
    for i in range(len(users)):
        k = rng.integers(FRIENDS_MIN, FRIENDS_MAX + 1)
        k_sim = int(round(k * SIMILAR_SHARE))
        pool = np.argsort(-jacc[i], kind="stable")[:SIMILAR_POOL]
        chosen = set(rng.choice(pool, size=k_sim, replace=False))
        while len(chosen) < k:
            j = rng.integers(len(users))
            if j != i:
                chosen.add(j)
        for j in chosen:
            a, b = sorted((users[i], users[j]))
            edges.add((a, b))
    return pd.DataFrame(sorted(edges), columns=["user_a", "user_b"])


def generate_library(books_df, ratings, to_read):
    """Egzemplarze (popularne książki mają ich więcej) + historia i aktywne wypożyczenia."""
    pop = ratings.book_id.value_counts().reindex(books_df.book_id).fillna(0)
    n_copies = np.clip(1 + (pop.rank(pct=True) * 4).round().astype(int), 1, 5)
    copies = pd.DataFrame({"book_id": np.repeat(books_df.book_id.values, n_copies.values)})
    copies.insert(0, "copy_id", np.arange(1, len(copies) + 1))
    copies_by_book = copies.groupby("book_id").copy_id.apply(list).to_dict()

    today = pd.Timestamp("2026-11-10")
    loans, busy = [], set()

    # Historia: każdy użytkownik wypożyczył kiedyś 3-8 z książek, które ocenił
    for uid, grp in ratings.groupby("user_id"):
        for bid in grp.book_id.sample(min(len(grp), rng.integers(3, 9)), random_state=int(uid)):
            cid = rng.choice(copies_by_book[bid])
            start = today - pd.Timedelta(days=int(rng.integers(40, 720)))
            loans.append((uid, cid, start.date(), (start + pd.Timedelta(days=int(rng.integers(7, 30)))).date()))

    # Aktywne: 0-2 książki z listy "chcę przeczytać"
    for uid, grp in to_read.groupby("user_id"):
        for bid in grp.book_id.sample(min(len(grp), rng.integers(0, 3)), random_state=int(uid)):
            free = [c for c in copies_by_book.get(bid, []) if c not in busy]
            if free:
                cid = rng.choice(free)
                busy.add(cid)
                start = today - pd.Timedelta(days=int(rng.integers(0, 30)))
                loans.append((uid, cid, start.date(), None))

    loans = pd.DataFrame(loans, columns=["user_id", "copy_id", "date_from", "date_to"])
    return copies, loans


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    books, ratings, tags, book_tags, to_read = load_raw()

    r = sample_users(ratings)
    keep_books = set(r.book_id)
    books_df = build_books(books, keep_books)
    genres_df = build_genres(books, tags, book_tags, keep_books)
    users = np.sort(r.user_id.unique())
    users_df = pd.DataFrame({"user_id": users,
                             "name": [f"{FIRST_NAMES[u % len(FIRST_NAMES)]} #{u}" for u in users]})
    tr = to_read[to_read.user_id.isin(users) & to_read.book_id.isin(keep_books)]
    tr = tr.merge(r[["user_id", "book_id"]], how="left", indicator=True)   # bez już ocenionych
    tr = tr[tr._merge == "left_only"][["user_id", "book_id"]]

    friends_df = generate_friendships(r)
    copies_df, loans_df = generate_library(books_df, r, tr)

    for name, df in [("users", users_df), ("books", books_df), ("book_genres", genres_df),
                     ("ratings", r), ("to_read", tr), ("friendships", friends_df),
                     ("copies", copies_df), ("loans", loans_df)]:
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:12s} {len(df):>8,} wierszy")

    deg = pd.concat([friends_df.user_a, friends_df.user_b]).value_counts()
    print(f"\nŚrednio znajomych na osobę: {deg.mean():.1f} (min {deg.min()}, max {deg.max()})")
    print(f"Aktywne wypożyczenia: {loans_df.date_to.isna().sum()}")


if __name__ == "__main__":
    main()
