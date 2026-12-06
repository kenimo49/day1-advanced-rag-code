"""グラフデータの読み込みと、Neo4jへの書き込み(講14)。

正解の関係表(`data/graph/`)は、これまでの講で使ってきた `data/files/` と同じデータセット
(Fernlight-RAG-Bench-ja)に同梱されている。講11で LLM が抜き出したグラフをこの正解と照らすのが講12、
Neo4j に入れて Cypher でたどれるようにするのが講14。
"""
import re
from pathlib import Path

import pyarrow.parquet as pq

from .kg import gold_key, norm

ROOT = Path(__file__).resolve().parent.parent
GRAPH_DIR = ROOT / "data" / "graph"

LABEL = {"Document": "F_Doc", "Article": "F_Article", "Table": "F_Table", "Dept": "F_Dept",
         "Role": "F_Role", "System": "F_System", "Topic": "F_Topic"}


def load_graph(graph_dir=GRAPH_DIR):
    """正解の関係表を読み込む。nodes は node_id → 行の辞書、edges・facts は行のリスト。"""
    nodes = {r["node_id"]: r for r in pq.read_table(graph_dir / "nodes.parquet").to_pylist()}
    edges = pq.read_table(graph_dir / "edges.parquet").to_pylist()
    facts = pq.read_table(graph_dir / "facts.parquet").to_pylist()
    return nodes, edges, facts


def gold_triples(nodes, edges):
    """edges を `kg.gold_key()` で比較できる形の集合にする(講12で抜き出し結果と照らす)。"""
    return {(gold_key(e["src"], nodes), e["rel"], gold_key(e["dst"], nodes)) for e in edges}


def gold_as_graphrag_triples(nodes, edges):
    """正解の関係表を `course.graphrag.build_graph()` に渡せる形(subject/objectが名前の文字列)にする
    (講17・18で、自分で抜き出す前の「抜き出しが完全な場合」のグラフとして使う)。
    """
    return [{"subject": nodes[e["src"]]["name"], "subject_type": nodes[e["src"]]["kind"], "relation": e["rel"],
             "object": nodes[e["dst"]]["name"], "object_type": nodes[e["dst"]]["kind"], "evidence": ""}
            for e in edges]


def _node_chunks(node, chunks_by_doc, max_chunks=3):
    """ノードの出どころのチャンク id を探す(文書なら先頭2件、条・表なら本文にラベルを含むもの)。

    講19で「どのチャンクから来た関係か」を本文と一緒に渡すのに使う。厳密な対応付けではなく、
    講座用の簡易版。
    """
    m = re.match(r"N_(D\d+)", node["node_id"])
    if not m or m.group(1) not in chunks_by_doc:
        return []
    cs = chunks_by_doc[m.group(1)]
    if node["kind"] == "Document":
        return [c["id"] for c in cs[:2]]
    label = node["name"].split(" ", 1)[1] if " " in node["name"] else node["name"]
    hit = [c["id"] for c in cs if norm(label) in norm(c["text"])]
    return hit[:max_chunks]


def load_neo4j(driver, nodes, edges, facts, chunks_by_doc=None):
    """正解の関係表を Neo4j に入れる(講14)。`F_` ラベルを使い、他のグラフと混ざらないようにする。

    一意制約 (`f_id`) を先に張ってから入れるので、同じ id を二重に作る競合(制約なしで並列に
    入れると起きる重複)を防げる。既存の F_ ノードは入れ直す前に消す。
    """
    with driver.session() as s:
        s.run("MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'F_') DETACH DELETE n")
        s.run("CREATE CONSTRAINT f_id IF NOT EXISTS FOR (n:F_Node) REQUIRE n.id IS UNIQUE")
        for n in nodes.values():
            chunks = _node_chunks(n, chunks_by_doc) if chunks_by_doc else []
            s.run(
                f"CREATE (x:F_Node:{LABEL[n['kind']]} "
                "{id:$id, name:$name, aliases:$al, valid_from:$vf, valid_to:$vt, chunks:$ch})",
                id=n["node_id"], name=n["name"],
                al=[a for a in (n["aliases"] or "").split(";") if a],
                vf=n["valid_from"] or None, vt=n["valid_to"] or None, ch=chunks,
            )
        for e in edges:
            s.run(
                f"MATCH (a:F_Node {{id:$a}}), (b:F_Node {{id:$b}}) "
                f"CREATE (a)-[:{e['rel']} {{doc:$doc, valid_from:$vf, valid_to:$vt}}]->(b)",
                a=e["src"], b=e["dst"], doc=e["doc_id"], vf=e["valid_from"] or None, vt=e["valid_to"] or None,
            )
        for f in facts:
            s.run(
                "CREATE (x:F_Node:F_Fact {id:$id, subject:$sub, value:$val, unit:$unit, "
                "valid_from:$vf, valid_to:$vt, source:$src})",
                id=f["fact_id"], sub=f["subject"], val=f["value"], unit=f["unit"],
                vf=f["valid_from"] or None, vt=f["valid_to"] or None, src=f["source_rule"],
            )
            for nid in (f["node_ids"] or "").split(";"):
                if nid:
                    s.run("MATCH (x:F_Fact {id:$f}), (n:F_Node {id:$n}) CREATE (x)-[:ABOUT]->(n)",
                          f=f["fact_id"], n=nid)
        return {
            "nodes": s.run("MATCH (n:F_Node) RETURN count(n) AS n").single()["n"],
            "rels": s.run("MATCH (:F_Node)-[r]->(:F_Node) RETURN count(r) AS n").single()["n"],
            "nodes_with_chunks": s.run("MATCH (n:F_Node) WHERE size(n.chunks) > 0 RETURN count(n) AS n").single()["n"],
        }
