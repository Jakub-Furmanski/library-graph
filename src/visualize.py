"""
Wizualizacje grafu:
    ego_html(G, user, recs)      - "mój graf": użytkownik, znajomi, ulubione książki, gatunki, rekomendacje
    explain_html(G, user, book)  - "dlaczego to polecam": ścieżki od użytkownika do rekomendowanej książki
    export_gexf(G)               - cały graf do Gephi (z wykrytymi społecznościami)

Uruchomienie:  python src/visualize.py   -> tworzy pliki w folderze output/
"""
from pathlib import Path

import networkx as nx
from pyvis.network import Network

from recommender import LIKE, liked_books, neighbors_of_type, similar_users

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"

COLORS = {"user": "#4C8BF5", "me": "#E8453C", "book": "#F4B400", "rec": "#0F9D58",
          "author": "#AB47BC", "genre": "#9E9E9E"}
SIZES = {"me": 35, "user": 16, "book": 14, "rec": 22, "author": 14, "genre": 20}


def short(text, n=30):
    return text if len(text) <= n else text[: n - 1] + "…"


def _label(G, n):
    d = G.nodes[n]
    return short(d.get("title") or d.get("name") or n)


def _tooltip(G, n):
    d = G.nodes[n]
    if d["type"] == "book":
        return (f"{d['title']}\n{d['author']} ({d['year']})\n"
                f"śr. ocena {d['avg_rating']} | dostępne {d['available']}/{d['copies']}")
    return f"{d['type']}: {d.get('name', n)}"


def _network(height):
    net = Network(height=f"{height}px", width="100%", bgcolor="#FFFFFF",
                  cdn_resources="in_line", notebook=False)
    net.set_options("""{
      "nodes": {"shape": "dot", "font": {"size": 18, "face": "arial"},
                "scaling": {"label": {"enabled": false}}},
      "edges": {"smooth": false, "color": {"inherit": "from"}},
      "physics": {"barnesHut": {"gravitationalConstant": -9000, "springLength": 160},
                  "stabilization": {"iterations": 300, "fit": true}},
      "interaction": {"hover": true, "tooltipDelay": 100}
    }""")
    return net


def _render(G, nodes, edges, roles, height):
    """nodes: lista węzłów, edges: (a, b, opis), roles: węzeł -> klucz z COLORS."""
    net = _network(height)
    for n in nodes:
        role = roles.get(n, G.nodes[n]["type"])
        net.add_node(n, label=_label(G, n), title=_tooltip(G, n),
                     color=COLORS[role], size=SIZES[role])
    for a, b, desc in edges:
        width = 3 if desc.startswith("★") else 1
        net.add_edge(a, b, title=desc, width=width)
    # Graf w ukrytej zakładce rysuje się w okienku o zerowym rozmiarze.
    # Gdy okienko zmieni rozmiar (np. po kliknięciu zakładki), dopasowujemy widok od nowa.
    fix = ("<script>new ResizeObserver(() => { if (window.network) "
           "{ network.redraw(); network.fit(); } }).observe(document.body);</script>")
    return net.generate_html().replace("</body>", fix + "</body>")


def ego_html(G, user, recs=(), max_books=15, max_friends=12, height=650):
    """Okolica użytkownika: ulubione książki, ich gatunki, znajomi i rekomendacje."""
    liked = sorted(liked_books(G, user),
                   key=lambda b: (-G[user][b]["rating"], -G.degree(b)))[:max_books]
    friends = sorted(neighbors_of_type(G, user, "user"), key=lambda f: -G.degree(f))[:max_friends]
    recs = [b for b in recs][:8]

    nodes, edges, roles = [user], [], {user: "me"}
    for bk in liked:
        nodes.append(bk)
        edges.append((user, bk, f"ocena {G[user][bk]['rating']}/5"))
    for fr in friends:
        nodes.append(fr)
        edges.append((user, fr, "znajomi"))
    genres = set()
    for bk in liked:
        for gn in neighbors_of_type(G, bk, "genre")[:1]:      # główny gatunek
            genres.add(gn)
            edges.append((bk, gn, "gatunek"))
    nodes += sorted(genres)
    for rb in recs:
        roles[rb] = "rec"
        nodes.append(rb)
        for fr in friends:                                   # skąd się wzięła rekomendacja
            if G.has_edge(fr, rb) and (G[fr][rb].get("rating") or 0) >= LIKE:
                edges.append((fr, rb, f"★ {G.nodes[fr]['name']} poleca"))
        for gn in neighbors_of_type(G, rb, "genre")[:1]:
            if gn in genres:
                edges.append((rb, gn, "gatunek"))
    return _render(G, list(dict.fromkeys(nodes)), edges, roles, height)


def explain_subgraph(G, user, book, max_each=5):
    """
    Zbiera ścieżki, które prowadzą od użytkownika do książki:
      ty - znajomy - książka
      ty - książka, którą lubisz - podobny użytkownik - książka
      ty - książka, którą lubisz - autor/gatunek - książka
    """
    liked = liked_books(G, user)
    nodes, edges = [user, book], []
    roles = {user: "me", book: "rec"}

    fans = [f for f in neighbors_of_type(G, user, "user")
            if G.has_edge(f, book) and (G[f][book].get("rating") or 0) >= LIKE]
    for f in fans[:max_each]:
        nodes.append(f)
        edges += [(user, f, "znajomi"), (f, book, f"★ ocena {G[f][book]['rating']}/5")]

    for other, sim in similar_users(G, user):
        if len([n for n in nodes if G.nodes[n]["type"] == "user"]) >= 2 * max_each + 1:
            break
        if other in nodes or not G.has_edge(other, book) or (G[other][book].get("rating") or 0) < LIKE:
            continue
        common = sorted(liked & liked_books(G, other), key=lambda b: -G.degree(b))[:1]
        for cb in common:
            nodes += [cb, other]
            edges += [(user, cb, f"ocena {G[user][cb]['rating']}/5"),
                      (cb, other, f"też lubi (podobieństwo {sim:.2f})"),
                      (other, book, f"★ ocena {G[other][book]['rating']}/5")]

    for hub in neighbors_of_type(G, book, "author") + neighbors_of_type(G, book, "genre"):
        via = sorted(liked & set(G.neighbors(hub)), key=lambda b: -G.degree(b))[:2]
        if via:
            nodes.append(hub)
            edges.append((hub, book, "★ " + G.nodes[hub]["type"]))
            for vb in via:
                nodes.append(vb)
                edges += [(user, vb, f"ocena {G[user][vb]['rating']}/5"), (vb, hub, G.nodes[hub]["type"])]

    return list(dict.fromkeys(nodes)), list(dict.fromkeys(edges)), roles


def explain_html(G, user, book, height=550):
    nodes, edges, roles = explain_subgraph(G, user, book)
    return _render(G, nodes, edges, roles, height)


def export_gexf(G, path=None):
    """Cały graf do Gephi. Atrybut 'community' = wykryta społeczność (Louvain) - pokoloruj po nim."""
    path = path or OUTPUT / "graf.gexf"
    path.parent.mkdir(exist_ok=True)
    comms = nx.community.louvain_communities(G, weight="weight", seed=42)
    H = nx.Graph()
    for i, c in enumerate(comms):
        for n in c:
            d = G.nodes[n]
            H.add_node(n, label=_label(G, n), type=d["type"], community=i)
    for a, b, d in G.edges(data=True):
        H.add_edge(a, b, type=d["type"], weight=float(d["weight"]))
    nx.write_gexf(H, path)
    return path, len(comms)


if __name__ == "__main__":
    from graph_builder import load_graph
    from recommender import hybrid

    G = load_graph()
    me = "u:1001"
    recs = [b for b, _ in hybrid(G, me)]
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "ego.html").write_text(ego_html(G, me, recs), encoding="utf-8")
    (OUTPUT / "dlaczego.html").write_text(explain_html(G, me, recs[0]), encoding="utf-8")
    p, k = export_gexf(G)
    print(f"output/ego.html, output/dlaczego.html  (otwórz w przeglądarce)")
    print(f"{p.name}: {k} społeczności - otwórz w Gephi")
