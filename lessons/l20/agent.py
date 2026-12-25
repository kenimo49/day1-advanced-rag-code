"""検索の道具をLLMに選ばせる(講20)。質問を見せて、`methods.TOOLS` の説明から1つ選ばせ、
選んだ道具で答える。ルール振り分け(router.py)と同じ質問サンプルで比べる。
道具は1問につき1回選ぶだけで、「足りなければ別の道具で探し直す」作りは入れていない。

速さ・費用を公平に比べるときは、router.py と両方を `DAY1_NO_CACHE=1` で回す(キャッシュに当たった側が
速く安く見えるため。course/llm.py 参照)。

使い方: python3 lessons/l20/agent.py [--n-per-type 10]
"""
import argparse
import os
import sys
import time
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
from methods import TOOLS, use  # noqa: E402
from router import QTYPES, sample  # noqa: E402

LARGE = "text-embedding-3-large"
CHOICE_SCHEMA = {"type": "object", "properties": {"method": {"type": "string", "enum": list(TOOLS)}},
                 "required": ["method"], "additionalProperties": False}
CHOICE_SYS = "質問に最も適した道具を1つ選んでください。\n" + "\n".join(f"- {k}: {v}" for k, v in TOOLS.items())


def choose(question, tag="l20-agent-choose"):
    out = llm.chat_json([{"role": "system", "content": CHOICE_SYS}, {"role": "user", "content": question}],
                        CHOICE_SCHEMA, tag=tag)
    return out["method"]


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
        t0 = time.time()
        method = choose(qa["question"])
        t_choose = time.time() - t0
        res, sec = use(method, qa, driver, index, bm25, byid)
        sec += t_choose  # 道具を選ぶ呼び出しの時間も含める(ルール振り分けには無い分)
        r = score_answer(qa, res["answer"])
        return {"qtype": qa["qtype"], "method": method, "correct": r["correct"], "sec": sec}

    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(run, questions))
    driver.close()

    n = len(rows)
    correct = sum(r["correct"] for r in rows) / n
    sec = sum(r["sec"] for r in rows) / n
    print(f"エージェント: 正答率 {correct:.3f}  平均 {sec:.1f}秒/問(n={n})")
    print("  " + llm.cost_line(mark))
    for t in QTYPES:
        rs = [r for r in rows if r["qtype"] == t]
        picks = {}
        for r in rs:
            picks[r["method"]] = picks.get(r["method"], 0) + 1
        print(f"  {t}: 正答率 {sum(r['correct'] for r in rs) / len(rs):.3f}  選んだ道具 {picks}")


if __name__ == "__main__":
    main()
