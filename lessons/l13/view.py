"""グラフをブラウザで描く(講13)。pyvis で単体のHTMLを作るので、Neo4j(講14)はまだ要らない。

`--source extract`(既定、l11の抜き出し結果 cache/kg/extract-*.json を名寄せせずそのまま描く)だと、
「経費精算システム」「精算くん」「EX」のように同じものが別ノードに分かれて出る様子がそのまま見える。
`--source gold` だと正解の関係表(別名はあらかじめ1ノードにまとまっている)を描く。

`--focus` で渡した名前を含むノードの周り(デフォルト2段)だけに絞れる。

使い方: python3 lessons/l13/view.py --focus 経費精算 [--source extract|gold] [--hops 2]
"""
import argparse
import json
import sys
from pathlib import Path

from pyvis.network import Network

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.graph import load_graph  # noqa: E402
from course.kg import norm  # noqa: E402

COLOR = {"Document": "#4e79a7", "Article": "#a0cbe8", "Table": "#f28e2b", "Dept": "#59a14f",
         "Role": "#b6992d", "System": "#e15759", "Topic": "#edc948"}


def from_gold():
    """正解の関係表から (nodes, edges) を作る。node は {"name","kind"}。edge は {"src","dst","rel"}。"""
    nodes, raw_edges, _ = load_graph()
    nodes = {nid: {"name": n["name"], "kind": n["kind"]} for nid, n in nodes.items()}
    edges = [{"src": e["src"], "dst": e["dst"], "rel": e["rel"]} for e in raw_edges]
    return nodes, edges


def from_extract(scope, names):
    """l11の抜き出し結果から (nodes, edges) を作る。名寄せはしない(subject/objectの文字列そのものが
    ノードの id になるので、別表記は別ノードのまま残る)。
    """
    path = ROOT / "cache" / "kg" / f"extract-{scope}-{names}.json"
    if not path.exists():
        sys.exit(f"{path} が無い。先に lessons/l11/extract.py を実行する")
    extracted = json.load(open(path))
    nodes, edges = {}, []
    for triples in extracted.values():
        for t in triples:
            for key, kind in ((t["subject"], t["subject_type"]), (t["object"], t["object_type"])):
                nodes.setdefault(key, {"name": key, "kind": kind})
            edges.append({"src": t["subject"], "dst": t["object"], "rel": t["relation"]})
    return nodes, edges


def neighborhood(focus, nodes, edges, hops):
    hit = {nid for nid, n in nodes.items() if focus and norm(focus) in norm(n["name"])}
    if not hit:
        return set(nodes), edges
    seen = set(hit)
    for _ in range(hops):
        nxt = {e["dst"] for e in edges if e["src"] in seen} | {e["src"] for e in edges if e["dst"] in seen}
        seen |= nxt
    return seen, [e for e in edges if e["src"] in seen and e["dst"] in seen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["extract", "gold"], default="extract")
    ap.add_argument("--all", action="store_true", help="--source extract のとき、l11 --all の結果を使う")
    ap.add_argument("--strict", action="store_true", help="--source extract のとき、l11 --strict の結果を使う")
    ap.add_argument("--focus", default=None, help="この文字を名前に含むノードの周りだけ描く")
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.source == "gold":
        nodes, edges = from_gold()
    else:
        nodes, edges = from_extract("all" if args.all else "sample10", "strict" if args.strict else "free")
    keep, edges = neighborhood(args.focus, nodes, edges, args.hops)

    net = Network(height="800px", width="100%", directed=True, notebook=False, cdn_resources="remote")
    for nid in keep:
        n = nodes[nid]
        net.add_node(nid, label=n["name"], title=f"{n['kind']}: {n['name']}", color=COLOR.get(n["kind"], "#bab0ac"))
    for e in edges:
        net.add_edge(e["src"], e["dst"], label=e["rel"], title=e["rel"])

    out = Path(args.out) if args.out else ROOT / "cache" / "kg" / f"view-{args.source}-{args.focus or 'all'}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(out), notebook=False, open_browser=False)
    print(f"ノード {len(keep)} 件・関係 {len(edges)} 件 → {out}")
    print("ブラウザでこの .html ファイルを開く")


if __name__ == "__main__":
    main()
