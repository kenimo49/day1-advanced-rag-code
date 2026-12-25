"""ルールで検索の道具を振り分ける(講20)。質問の型(qtype)だけで決める単純なルール:
「全部挙げる」「時点」の質問はCypherに、それ以外はhybridに回す。

注意: ここで見ている qtype は、評価セットに付いた正解のラベル。実際の質問には付いていないので、本番で
このルールを使うなら、型を当てる段が別に要る。ここでは「型が分かっているときの上限」として比べる相手に置く。
基準日の有無は見ていない。

使い方: python3 lessons/l20/router.py [--n-per-type 10]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import llm  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs, load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import use  # noqa: E402

LARGE = "text-embedding-3-large"
QTYPES = ["single", "multi_hop", "enumerate", "as_of"]


def route(qtype):
    return "cypher" if qtype in ("enumerate", "as_of") else "hybrid"


def sample(n_per_type):
    qs = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if "keys" in qa["answer"]]
    out = []
    for t in QTYPES:
        rows = [q for q in qs if q["qtype"] == t]
        out += sorted(rows, key=lambda q: q["qa_id"])[:n_per_type]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-type", type=int, default=10)
    args = ap.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    docs = load_docs(ROOT / "data" / "files" / "dirty")
    chunks = [c for d in docs for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag="l20-build")
    bm25 = BM25Index(chunks)
    byid = {c["id"]: c for c in chunks}

    questions = sample(args.n_per_type)
    mark = llm.cost_mark()

    def run(qa):
        method = route(qa["qtype"])
        res, sec = use(method, qa, driver, index, bm25, byid)
        r = score_answer(qa, res["answer"])
        return {"qtype": qa["qtype"], "method": method, "correct": r["correct"], "sec": sec}

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(run, questions))
    driver.close()

    n = len(rows)
    correct = sum(r["correct"] for r in rows) / n
    sec = sum(r["sec"] for r in rows) / n
    print(f"ルール振り分け: 正答率 {correct:.3f}  平均 {sec:.1f}秒/問(n={n})")
    print("  " + llm.cost_line(mark))
    for t in QTYPES:
        rs = [r for r in rows if r["qtype"] == t]
        print(f"  {t}: 正答率 {sum(r['correct'] for r in rs) / len(rs):.3f}  使った道具 {rs[0]['method']}")


if __name__ == "__main__":
    main()
