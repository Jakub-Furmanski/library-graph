"""
Krok 4: obsługa biblioteki - wypożycz, oddaj, zarezerwuj, oceń.

Każda operacja zmienia od razu DWIE rzeczy:
  1) tabele (loans / reservations / ratings) - to, co zapisujemy do CSV,
  2) graf - więc rekomendacje od razu "widzą" zmianę.

Rezerwacje działają jak kolejka: gdy ktoś oddaje książkę, a ktoś inny na nią czeka,
egzemplarz od razu trafia do pierwszej osoby z kolejki.

Uruchomienie (demo, niczego nie zapisuje):  python src/library.py
"""
from datetime import date
from pathlib import Path

import pandas as pd

from graph_builder import (DATA, RATING_WEIGHT, BORROW_BONUS, TO_READ_WEIGHT,
                           load_graph, read_csv_tables, save_graph)

MAX_ACTIVE_LOANS = 5


class LibraryError(Exception):
    """Błąd operacji bibliotecznej (np. brak wolnych egzemplarzy)."""


class Library:
    """Biblioteka w trybie plików CSV. Wersja z bazą: db.Neo4jLibrary (ta sama logika + zapis do Neo4j)."""
    backend = "pliki CSV"

    def __init__(self, G=None, tables=None):
        tables = tables if tables is not None else read_csv_tables()
        self.G = G if G is not None else load_graph()
        self.copies = tables["copies"]
        self.loans = tables["loans"]
        self.ratings = tables["ratings"]
        self.reservations = tables["reservations"]

    # ---------------- pomocnicze ----------------

    @staticmethod
    def _uid(user):          # przyjmujemy "u:12" albo 12
        return int(str(user).removeprefix("u:"))

    @staticmethod
    def _bid(book):
        return int(str(book).removeprefix("b:"))

    def _active(self):
        return self.loans[self.loans.date_to.isna()]

    def _free_copies(self, book_id):
        busy = set(self._active().copy_id)
        ids = self.copies.loc[self.copies.book_id == book_id, "copy_id"]
        return [c for c in ids if c not in busy]

    def _check(self, user_id, book_id):
        if f"u:{user_id}" not in self.G:
            raise LibraryError(f"Nie ma użytkownika {user_id}")
        if f"b:{book_id}" not in self.G:
            raise LibraryError(f"Nie ma książki {book_id}")

    def _mark_borrowed_in_graph(self, user_id, book_id):
        G, un, bn = self.G, f"u:{user_id}", f"b:{book_id}"
        G.nodes[bn]["available"] -= 1
        if G.has_edge(un, bn):
            e = G[un][bn]
            if not e["borrowed"]:
                e["borrowed"] = True
                e["weight"] += BORROW_BONUS
        else:
            G.add_edge(un, bn, type="interacted", rating=None, to_read=False,
                       borrowed=True, weight=TO_READ_WEIGHT + BORROW_BONUS)

    def _start_loan(self, user_id, book_id, copy_id):
        row = pd.DataFrame([{"user_id": user_id, "copy_id": copy_id,
                             "date_from": date.today().isoformat(), "date_to": None}])
        self.loans = pd.concat([self.loans, row], ignore_index=True)
        self._mark_borrowed_in_graph(user_id, book_id)

    # ---------------- zapytania ----------------

    def book_info(self, book):
        bid = self._bid(book)
        d = self.G.nodes[f"b:{bid}"]
        queue = self.reservations[self.reservations.book_id == bid]
        return {"title": d["title"], "author": d["author"], "copies": d["copies"],
                "available": d["available"], "queue": len(queue)}

    def user_loans(self, user):
        uid = self._uid(user)
        act = self._active()
        act = act[act.user_id == uid].merge(self.copies, on="copy_id")
        return [(f"b:{r.book_id}", self.G.nodes[f"b:{r.book_id}"]["title"], r.date_from)
                for r in act.itertuples()]

    def user_reservations(self, user):
        uid = self._uid(user)
        res = self.reservations[self.reservations.user_id == uid]
        return [(f"b:{r.book_id}", self.G.nodes[f"b:{r.book_id}"]["title"]) for r in res.itertuples()]

    # ---------------- operacje ----------------

    def borrow(self, user, book):
        uid, bid = self._uid(user), self._bid(book)
        self._check(uid, bid)
        if len(self.user_loans(uid)) >= MAX_ACTIVE_LOANS:
            raise LibraryError(f"Limit {MAX_ACTIVE_LOANS} wypożyczeń naraz")
        if any(b == f"b:{bid}" for b, _, _ in self.user_loans(uid)):
            raise LibraryError("Masz już tę książkę")
        free = self._free_copies(bid)
        if not free:
            raise LibraryError("Brak wolnych egzemplarzy - możesz zarezerwować")
        self._start_loan(uid, bid, free[0])
        return free[0]

    def return_book(self, user, book):
        uid, bid = self._uid(user), self._bid(book)
        act = self._active().merge(self.copies, on="copy_id")
        hit = act[(act.user_id == uid) & (act.book_id == bid)]
        if hit.empty:
            raise LibraryError("Ten użytkownik nie ma tej książki")
        copy_id = hit.copy_id.iloc[0]
        mask = (self.loans.user_id == uid) & (self.loans.copy_id == copy_id) & self.loans.date_to.isna()
        self.loans.loc[mask, "date_to"] = date.today().isoformat()
        self.G.nodes[f"b:{bid}"]["available"] += 1

        # Ktoś czeka w kolejce? Egzemplarz od razu przechodzi do niego.
        queue = self.reservations[self.reservations.book_id == bid]
        if not queue.empty:
            nxt = int(queue.user_id.iloc[0])
            self.reservations = self.reservations.drop(queue.index[0])
            self._start_loan(nxt, bid, copy_id)
            return nxt          # kto dostał książkę z kolejki
        return None

    def reserve(self, user, book):
        uid, bid = self._uid(user), self._bid(book)
        self._check(uid, bid)
        if self._free_copies(bid):
            raise LibraryError("Są wolne egzemplarze - możesz od razu wypożyczyć")
        r = self.reservations
        if ((r.user_id == uid) & (r.book_id == bid)).any():
            raise LibraryError("Już masz rezerwację tej książki")
        row = pd.DataFrame([{"user_id": uid, "book_id": bid, "date": date.today().isoformat()}])
        self.reservations = pd.concat([self.reservations, row], ignore_index=True)
        queue = self.reservations[self.reservations.book_id == bid]
        return len(queue)       # miejsce w kolejce

    def rate(self, user, book, rating):
        uid, bid = self._uid(user), self._bid(book)
        self._check(uid, bid)
        if rating not in RATING_WEIGHT:
            raise LibraryError("Ocena musi być od 1 do 5")
        mask = (self.ratings.user_id == uid) & (self.ratings.book_id == bid)
        if mask.any():
            self.ratings.loc[mask, "rating"] = rating
        else:
            row = pd.DataFrame([{"user_id": uid, "book_id": bid, "rating": rating}])
            self.ratings = pd.concat([self.ratings, row], ignore_index=True)

        G, un, bn = self.G, f"u:{uid}", f"b:{bid}"
        borrowed = G[un][bn]["borrowed"] if G.has_edge(un, bn) else False
        G.add_edge(un, bn, type="interacted", rating=rating, to_read=False, borrowed=borrowed,
                   weight=RATING_WEIGHT[rating] + (BORROW_BONUS if borrowed else 0))

    def save(self):
        self.loans.to_csv(DATA / "loans.csv", index=False)
        self.reservations.to_csv(DATA / "reservations.csv", index=False)
        self.ratings.to_csv(DATA / "ratings.csv", index=False)
        save_graph(self.G)


# ---------------- demo ----------------

if __name__ == "__main__":
    from recommender import hybrid

    lib = Library()
    G = lib.G
    me, other = "u:1001", "u:125"

    def show_recs(label):
        print(f"\n{label}")
        for i, (bk, (_, why)) in enumerate(hybrid(G, me, k=5), 1):
            print(f"  {i}. {G.nodes[bk]['title'][:50]:50s} | {why}")

    show_recs("Rekomendacje na start:")
    first = hybrid(G, me, k=1)[0][0]
    print(f"\n> Wypożyczam: {G.nodes[first]['title']}  ->  {lib.book_info(first)}")
    lib.borrow(me, first)
    print(f"  po wypożyczeniu: {lib.book_info(first)}")
    print(f"  moje wypożyczenia: {[t for _, t, _ in lib.user_loans(me)]}")

    print("\n> Oddaję i oceniam na 5/5")
    lib.return_book(me, first)
    lib.rate(me, first, 5)
    show_recs("Rekomendacje po ocenie (książka znika, reszta się przesuwa):")

    # Rezerwacja: wypożyczamy wszystkie egzemplarze jakiejś małej książki
    bk = next(n for n, d in G.nodes(data=True) if d["type"] == "book" and d["copies"] == 1
              and d["available"] == 1 and d["title"].isascii())
    print(f"\n> Rezerwacje na '{G.nodes[bk]['title']}' (1 egzemplarz)")
    lib.borrow(other, bk)
    try:
        lib.borrow(me, bk)
    except LibraryError as e:
        print(f"  borrow -> błąd: {e}")
    print(f"  reserve -> miejsce w kolejce: {lib.reserve(me, bk)}")
    got = lib.return_book(other, bk)
    print(f"  {G.nodes[other]['name']} oddaje -> książkę dostaje z kolejki: {G.nodes[f'u:{got}']['name']}")
    print(f"  moje wypożyczenia: {[t for _, t, _ in lib.user_loans(me)]}")
    print("\n(demo niczego nie zapisało - do zapisu służy lib.save())")
