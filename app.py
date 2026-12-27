"""
Aplikacja webowa: Biblioteka grafowa.
Wymaga działającej bazy Neo4j (instancja RUNNING w Neo4j Desktop).

Uruchomienie:  streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

import analysis as an                                          # noqa: E402
from db import FRIENDS_QUERY, DatabaseUnavailable, open_library  # noqa: E402
from evaluate import EVAL_FILE, evaluate                       # noqa: E402
from library import LibraryError                               # noqa: E402
from recommender import (STRATEGIES, hybrid, liked_books, neighbors_of_type,  # noqa: E402
                         popular, top)
from visualize import ego_html, explain_html                    # noqa: E402

st.set_page_config(page_title="Biblioteka grafowa", page_icon="📚", layout="wide")

STRATEGY_NAMES = {
    "hybrid": "Hybryda (wszystko razem)",
    "content": "Podobne książki (autor, gatunek)",
    "similar_users": "Ludzie o podobnym guście",
    "friends": "Znajomi",
    "pagerank": "Personalized PageRank",
    "cypher": "Znajomi - zapytanie Cypher w Neo4j",
}


# ---------------- stan aplikacji ----------------

if "lib" not in st.session_state:
    try:
        with st.spinner("Wczytuję graf z bazy Neo4j..."):
            st.session_state.lib = open_library()
    except DatabaseUnavailable as e:
        st.title("📚 Biblioteka")
        st.error(f"**Brak połączenia z bazą danych.**\n\n{e}")
        if st.button("Spróbuj ponownie"):
            st.rerun()
        st.stop()
lib = st.session_state.lib
G = lib.G

if "msg" in st.session_state:                 # komunikat po akcji (przetrwa st.rerun)
    kind, text = st.session_state.pop("msg")
    getattr(st, kind)(text)


def action(fn, *args, ok):
    try:
        res = fn(*args)
        st.session_state.msg = ("success", ok(res) if callable(ok) else ok)
    except LibraryError as e:
        st.session_state.msg = ("error", str(e))
    st.rerun()


# ---------------- pasek boczny ----------------

users = sorted((n for n, t in G.nodes(data="type") if t == "user"), key=lambda n: int(n[2:]))
with st.sidebar:
    st.title("📚 Biblioteka")
    user = st.selectbox("Zalogowany jako", users, index=users.index("u:1001"),
                        format_func=lambda n: G.nodes[n]["name"])
    st.metric("Polubione książki", len(liked_books(G, user)))
    c1, c2 = st.columns(2)
    c1.metric("Znajomi", len(neighbors_of_type(G, user, "user")))
    c2.metric("Wypożyczone", len(lib.user_loans(user)))
    st.divider()
    st.caption("Baza: **Neo4j** · zmiany zapisują się od razu")
    st.caption(f"Graf: {G.number_of_nodes():,} węzłów, {G.number_of_edges():,} krawędzi")


tab_rec, tab_mine, tab_graph, tab_why, tab_an = st.tabs(
    ["⭐ Rekomendacje", "📖 Moje książki", "🕸️ Mój graf", "❓ Dlaczego?", "📊 Analiza"])


# ---------------- rekomendacje ----------------

def get_recs(strategy, k, only_available):
    if strategy == "hybrid":
        return hybrid(G, user, k=k, only_available=only_available)
    if strategy == "cypher":
        recs = lib.friends_cypher(user, limit=k * 3)
        if only_available:
            recs = [r for r in recs if G.nodes[r[0]]["available"] > 0]
        return recs[:k]
    scores = STRATEGIES[strategy](G, user) if liked_books(G, user) else popular(G, user)
    if only_available:
        scores = {b: v for b, v in scores.items() if G.nodes[b]["available"] > 0}
    return top(scores, k)


with tab_rec:
    c1, c2, c3 = st.columns([2, 1, 1])
    strategy = c1.selectbox("Strategia", list(STRATEGY_NAMES), format_func=STRATEGY_NAMES.get)
    k = c2.slider("Ile", 5, 20, 10)
    only_av = c3.checkbox("Tylko dostępne", value=True)

    if strategy == "cypher":
        with st.expander("Zapytanie Cypher wykonywane w bazie"):
            st.code(FRIENDS_QUERY.strip(), language="cypher")
    recs = get_recs(strategy, k, only_av)
    st.session_state.recs = [b for b, _ in recs]
    for i, (bk, (score, why)) in enumerate(recs, 1):
        d = G.nodes[bk]
        with st.container(border=True):
            body, btn = st.columns([6, 2])
            body.markdown(f"**{i}. {d['title']}**  \n{d['author']}"
                          f" · {d['year'] or '?'} · ⭐ {d['avg_rating']}")
            body.caption(f"💡 {why}")
            btn.caption(f"Dostępne: {d['available']}/{d['copies']}")
            if d["available"] > 0:
                if btn.button("Wypożycz", key=f"b_{bk}"):
                    action(lib.borrow, user, bk, ok=f"Wypożyczono: {d['title']}")
            elif btn.button("Zarezerwuj", key=f"r_{bk}"):
                action(lib.reserve, user, bk, ok=lambda pos: f"Zarezerwowano, miejsce w kolejce: {pos}")


# ---------------- moje książki ----------------

with tab_mine:
    st.subheader("Wypożyczone teraz")
    loans = lib.user_loans(user)
    if not loans:
        st.info("Nic nie masz wypożyczonego.")
    for bk, title, since in loans:
        c1, c2, c3 = st.columns([5, 2, 2])
        c1.write(f"**{title}**  \nod {since}")
        rating = c2.selectbox("Ocena", [None, 5, 4, 3, 2, 1], key=f"rt_{bk}",
                              format_func=lambda r: "— bez oceny —" if r is None else "⭐" * r)
        if c3.button("Oddaj", key=f"ret_{bk}"):
            if rating:
                lib.rate(user, bk, rating)
            action(lib.return_book, user, bk,
                   ok=lambda nxt: "Oddano" + (f" - książka przeszła do: {G.nodes[f'u:{nxt}']['name']}"
                                              if nxt else ""))

    st.subheader("Rezerwacje")
    res = lib.user_reservations(user)
    if not res:
        st.caption("Brak rezerwacji.")
    for bk, title in res:
        st.write(f"⏳ {title}")

    st.subheader("Ulubione (ocena 4-5)")
    liked = sorted(liked_books(G, user), key=lambda b: -G[user][b]["rating"])
    st.write(", ".join(f"{G.nodes[b]['title']} ({G[user][b]['rating']}★)" for b in liked[:30])
             + (" …" if len(liked) > 30 else ""))


# ---------------- graf ----------------

with tab_graph:
    st.caption("🔴 ty · 🔵 znajomi · 🟡 twoje ulubione · 🟢 rekomendacje · ⚪ gatunki. "
               "Węzły można przeciągać, kółkiem przybliżać, najechać - szczegóły. "
               "Pogrubione krawędzie = znajomy poleca rekomendowaną książkę.")
    c1, c2 = st.columns(2)
    nb = c1.slider("Ulubionych książek", 5, 30, 15)
    nf = c2.slider("Znajomych", 5, 30, 12)
    st.iframe(ego_html(G, user, st.session_state.recs, max_books=nb, max_friends=nf), height=670)


# ---------------- dlaczego ----------------

with tab_why:
    if not st.session_state.recs:
        st.info("Brak rekomendacji.")
    else:
        bk = st.selectbox("Rekomendacja", st.session_state.recs,
                          format_func=lambda b: G.nodes[b]["title"])
        st.caption("Ścieżki od ciebie (🔴) do książki (🟢): przez znajomych, przez ludzi o podobnym "
                   "guście (wspólna ulubiona książka) oraz przez autora i gatunki. "
                   "Pogrubione = ostatni krok do rekomendacji.")
        st.iframe(explain_html(G, user, bk), height=570)


# ---------------- analiza ----------------

def show_query(q):
    with st.expander("Zapytanie Cypher"):
        st.code(q.strip(), language="cypher")


def section(title, fn):
    """Każda sekcja osobno: błąd w jednej nie psuje reszty, a jego treść widać na ekranie."""
    st.header(title)
    try:
        fn()
    except Exception as e:
        st.error(f"Błąd w tej sekcji: {type(e).__name__}: {e}")


def sec_overview():
    o = an.cypher_df(lib.driver, an.Q_OVERVIEW).iloc[0]
    cols = st.columns(6)
    for col, (label, key) in zip(cols, [("Czytelnicy", "uzytkownicy"), ("Książki", "ksiazki"),
                                        ("Oceny", "oceny"), ("Egzemplarze", "egzemplarze"),
                                        ("Wypożyczone teraz", "wypozyczone_teraz"),
                                        ("Rezerwacje", "rezerwacje")]):
        col.metric(label, f"{int(o[key]):,}".replace(",", " "))
    st.caption(f"Wypożyczonych jest {100 * o['wypozyczone_teraz'] / o['egzemplarze']:.1f}% egzemplarzy.")
    show_query(an.Q_OVERVIEW)


def sec_reading():
    c1, c2 = st.columns(2)
    r = an.cypher_df(lib.driver, an.Q_RATINGS)
    r["ocena"] = r["ocena"].astype(str)
    c1.subheader("Rozkład ocen")
    c1.bar_chart(r, x="ocena", y="liczba", x_label="ocena (gwiazdki)", y_label="liczba ocen", sort=False)
    g = an.cypher_df(lib.driver, an.Q_GENRES)
    c2.subheader("Gatunki wg liczby ocen")
    c2.bar_chart(g.head(15), x="gatunek", y="ocen", horizontal=True, sort="-ocen",
                 x_label="", y_label="liczba ocen")
    with st.expander("Wszystkie gatunki ze średnią oceną"):
        st.dataframe(g, hide_index=True)
    c1, c2 = st.columns(2)
    c1.subheader("Najczęściej oceniani autorzy")
    c1.dataframe(an.cypher_df(lib.driver, an.Q_AUTHORS), hide_index=True)
    c2.subheader("Najczęściej wypożyczane książki")
    c2.dataframe(an.cypher_df(lib.driver, an.Q_MOST_BORROWED), hide_index=True)
    show_query(an.Q_GENRES)


def sec_stock():
    st.caption("Które książki i gatunki warto dokupić? Popyt = osoby z książką na liście "
               "„chcę przeczytać”, w przeliczeniu na jeden egzemplarz.")
    d = an.cypher_df(lib.driver, an.Q_GENRE_DEMAND)
    st.bar_chart(d.head(15), x="gatunek", y="popyt_na_egzemplarz", horizontal=True,
                 sort="-popyt_na_egzemplarz", x_label="", y_label="chętnych na 1 egzemplarz")
    with st.expander("Szczegóły wg gatunku (obłożenie, popyt)"):
        st.dataframe(d, hide_index=True)
    st.subheader("Książki bez wolnych egzemplarzy")
    st.dataframe(an.cypher_df(lib.driver, an.Q_SHORTAGES), hide_index=True)
    show_query(an.Q_SHORTAGES)


@st.cache_data(show_spinner="Szukam społeczności czytelników...")
def cached_communities(_lib):
    comm, source = an.communities(_lib.driver, _lib.G)
    return an.community_profiles(_lib.G, comm), source, comm.spolecznosc.nunique()


@st.cache_data(show_spinner="Porównuję gusty znajomych...")
def cached_similarity(_lib):
    return an.friend_similarity(_lib.G)


def sec_social():
    c1, c2 = st.columns(2)
    deg = an.cypher_df(lib.driver, an.Q_FRIEND_DEGREE)
    hist = deg.znajomych.value_counts().sort_index().rename_axis("znajomych").reset_index(name="osob")
    c1.subheader("Ilu znajomych mają czytelnicy")
    c1.bar_chart(hist, x="znajomych", y="osob", x_label="liczba znajomych", y_label="liczba osób")
    c2.subheader("Najbardziej towarzyscy")
    c2.dataframe(deg.head(8), hide_index=True)

    st.subheader("Czy znajomi mają podobny gust?")
    sim = cached_similarity(lib)
    f, r = sim.srednie_podobienstwo
    st.bar_chart(sim, x="pary", y="srednie_podobienstwo", horizontal=True, sort=False, height=170,
                 x_label="", y_label="średnie podobieństwo ulubionych książek (Jaccard)")
    st.caption(f"Znajomi mają średnio **{f / r:.1f}× bardziej podobny gust** niż losowe pary - "
               "dlatego rekomendacje od znajomych działają.")

    st.subheader("Kluby czytelnicze (wykryte społeczności)")
    prof, source, n = cached_communities(lib)
    st.caption(f"Algorytm: {source}. Znaleziono {n} społeczności, poniżej największe. "
               "„Wyróżnik” = gatunki, które dana grupa lubi wyraźnie bardziej niż ogół (×2 = dwa razy częściej).")
    st.dataframe(prof, hide_index=True)
    show_query(an.Q_GDS_PROJECT + "\n" + an.Q_GDS_LOUVAIN)


def sec_eval():
    st.caption("Ukrywamy 20% ulubionych książek 100 losowym czytelnikom i sprawdzamy, ile z nich "
               "każda strategia „odgadnie” w swoim top 10. Punkt odniesienia: wszystkim te same, "
               "najpopularniejsze książki.")
    if st.button("🔄 Przelicz (ok. 2 minuty)"):
        bar = st.progress(0.0, text="Liczę...")
        df = evaluate(G, progress=lambda i, n: bar.progress(i / n, text=f"Czytelnik {i}/{n}"))
        df.to_csv(EVAL_FILE, index=False)
        bar.empty()
    if not EVAL_FILE.exists():
        st.info("Jeszcze nie policzone - kliknij „Przelicz”.")
        return
    import pandas as pd
    df = pd.read_csv(EVAL_FILE)
    st.bar_chart(df, x="strategia", y="precision@10", horizontal=True, sort="-precision@10",
                 height=260, x_label="", y_label="precision@10 (więcej = lepiej)")
    base = df.loc[df.strategia.str.startswith("Popularne"), "precision@10"].iloc[0]
    best = df.sort_values("precision@10").iloc[-1]
    st.caption(f"Najlepsza: **{best.strategia}** - {best['precision@10'] / base:.1f}× lepiej "
               "niż polecanie wszystkim tego samego.")
    st.dataframe(df, hide_index=True)


with tab_an:
    section("1. Przegląd bazy", sec_overview)
    section("2. Co czytają ludzie", sec_reading)
    section("3. Zarządzanie księgozbiorem", sec_stock)
    section("4. Sieć społeczna", sec_social)
    section("5. Skuteczność rekomendacji", sec_eval)
