"""コードからグラフを作る(講24)。この配布コード自体(`course/`・`lessons/`)をastで読み、
モジュール・クラス・関数と、呼び出し・importの関係をグラフにする。講10のオントロジーの考え方
(ノードの種類・関係の種類を先に決める)がコードにもそのまま使えることを見せる。

使い方: python3 lessons/l24/build.py [--neo4j]
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.codegraph import build  # noqa: E402


def target_files():
    return sorted((ROOT / "course").glob("*.py")) + sorted(ROOT.glob("lessons/l*/*.py"))


def load_to_neo4j(g, driver):
    with driver.session() as s:
        s.run("MATCH (n) WHERE n.CG = true DETACH DELETE n")
        for n, d in g.nodes(data=True):
            s.run("CREATE (:CodeNode:C_Node {CG: true, id: $id, kind: $kind, file: $file})",
                  id=n, kind=d["kind"], file=d.get("file"))
        for u, v, d in g.edges(data=True):
            s.run(f"MATCH (a:C_Node {{CG: true, id: $u}}), (b:C_Node {{CG: true, id: $v}}) "
                  f"CREATE (a)-[:{d['rel']}]->(b)", u=u, v=v)
        counts = {
            "nodes": s.run("MATCH (n:C_Node) RETURN count(n) AS n").single()["n"],
            "rels": s.run("MATCH (:C_Node)-[r]->(:C_Node) RETURN count(r) AS n").single()["n"],
        }
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neo4j", action="store_true", help="Neo4jにも入れる(CodeNodeラベル)")
    args = ap.parse_args()

    files = target_files()
    g = build(ROOT, files)
    by_kind = {}
    for _, d in g.nodes(data=True):
        by_kind[d["kind"]] = by_kind.get(d["kind"], 0) + 1
    by_rel = {}
    for _, _, d in g.edges(data=True):
        by_rel[d["rel"]] = by_rel.get(d["rel"], 0) + 1
    print(f"ファイル {len(files)}本、ノード {g.number_of_nodes()}件({by_kind})")
    print(f"関係 {g.number_of_edges()}件({by_rel})")

    if args.neo4j:
        from neo4j import GraphDatabase
        uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
        user = os.environ.get("NEO4J_USER", "neo4j")
        password = os.environ.get("NEO4J_PASSWORD", "password")
        driver = GraphDatabase.driver(uri, auth=(user, password))
        counts = load_to_neo4j(g, driver)
        driver.close()
        print(f"Neo4jへ投入: nodes {counts['nodes']}  rels {counts['rels']}")


if __name__ == "__main__":
    main()
