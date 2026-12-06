"""一意制約なしでの重複を再現する(講14の実演用)。

講14本編の `load.py` は常に `CREATE CONSTRAINT f_id ... IS UNIQUE` を先に張ってから入れるため、
そのままでは「制約なしで並列に投入すると重複する」様子を見せられない。
このスクリプトは本番の `F_` グラフとは別の `Demo_Doc` ラベルを使い、2段階で実演する。

  1. 制約なしで、同じ id を持つノードを2回 CREATE する
     → 「並列に投入すると同じ文書のノードが重複して作られる」を再現(ノード数2)
  2. 片付けてから一意制約を張り、同じことをもう一度試す
     → 2回目の CREATE が ConstraintError で弾かれる(ノード数1のまま)

`F_` ラベルを一切触らないので、講14本編で `load.py` を実行済みかどうかに関係なく
繰り返し試せる。終了時に Demo_Doc ノードと一意制約を両方片付ける。

Neo4j の起動は `docs/setup-guide.md` を参照。

使い方: python3 lessons/l14/duplicate_demo.py
"""
import os

from neo4j import GraphDatabase
from neo4j.exceptions import ConstraintError

DEMO_ID = "demo-d01"


def cleanup(session):
    session.run("MATCH (n:Demo_Doc) DETACH DELETE n")
    session.run("DROP CONSTRAINT demo_doc_id IF EXISTS")


def count_demo_nodes(session):
    return session.run("MATCH (n:Demo_Doc {id:$id}) RETURN count(n) AS n", id=DEMO_ID).single()["n"]


def create_once(session):
    session.run("CREATE (:Demo_Doc {id:$id, title:'旅費規程'})", id=DEMO_ID)


def main():
    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    with driver.session() as s:
        cleanup(s)

        print("== 1. 制約なしで、同じ文書を2回投入(並列投入のつもりで) ==")
        create_once(s)
        create_once(s)
        print(f"Demo_Doc(id={DEMO_ID}) の件数: {count_demo_nodes(s)}  ← 2件、重複が起きた")

        cleanup(s)

        print("\n== 2. 一意制約を張ってから、同じことをもう一度試す ==")
        s.run("CREATE CONSTRAINT demo_doc_id IF NOT EXISTS FOR (n:Demo_Doc) REQUIRE n.id IS UNIQUE")
        create_once(s)
        try:
            create_once(s)
        except ConstraintError as e:
            print(f"2回目の投入が弾かれた: {type(e).__name__}: {e.message}")
        print(f"Demo_Doc(id={DEMO_ID}) の件数: {count_demo_nodes(s)}  ← 1件のまま、重複が防がれた")

        cleanup(s)

    driver.close()
    print("\n(Demo_Doc ノードと一意制約を片付けました。F_ラベルの本番グラフには触れていません)")


if __name__ == "__main__":
    main()
