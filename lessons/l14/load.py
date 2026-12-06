"""正解の関係表をNeo4jに入れる(講14)。`F_`ラベルを使うので、同じNeo4jに他のグラフが
入っていても混ざらない(入れ直す前に `F_` が付くノードだけ消す)。

出どころのチャンク(見出しで切った struct800、汚れあり版)をノードに持たせたい場合は
`--with-chunks` を付ける(講19で本文を一緒に渡すのに使う。見つからないノードは空のまま)。

Neo4j の起動は `docs/setup-guide.md`(`docker compose -f setup/docker-compose.yml up -d`)を参照。
接続先は環境変数 `NEO4J_URI`・`NEO4J_USER`・`NEO4J_PASSWORD`(既定: bolt://127.0.0.1:7687 / neo4j / password)。

使い方: python3 lessons/l14/load.py [--with-chunks]
"""
import argparse
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct  # noqa: E402
from course.graph import load_graph, load_neo4j  # noqa: E402
from course.loader import load_docs  # noqa: E402


def chunks_by_doc():
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    by_doc = {}
    for d in docs:
        by_doc[d["doc_id"]] = struct(d, 800)
    return by_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-chunks", action="store_true")
    args = ap.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    nodes, edges, facts = load_graph()
    cbd = chunks_by_doc() if args.with_chunks else None
    counts = load_neo4j(driver, nodes, edges, facts, chunks_by_doc=cbd)
    driver.close()
    print(f"nodes {counts['nodes']}  rels {counts['rels']}  nodes_with_chunks {counts['nodes_with_chunks']}")


if __name__ == "__main__":
    main()
