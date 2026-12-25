"""質問からCypherを作らせる(講19)。全部挙げる型(enumerate)の質問で、ベクトルのみ・hybrid・
Cypher+ベクトルを比べる。LLMが書いたCypherは失敗することがあるので、失敗を減らす工夫を入れる:
- スキーマに加えて、よくある形の例を2つ渡す(`course/cypher.py` の EXAMPLES)
- エラーになったら、エラー内容を見せて1回だけ書き直させる
- 結果が空、または本文(chunk)が取れなければ hybrid の検索結果に戻す(グラフだけで答えさせない)

Neo4jに正解の関係表が入っていること(`python3 lessons/l14/load.py --with-chunks`)が前提。

使い方: python3 lessons/l19/text2cypher.py [--n 件数]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import cypher, graphrag, llm  # noqa: E402
from course.answer import answer  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs, load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex, rrf  # noqa: E402

LARGE = "text-embedding-3-large"
T2C_SCHEMA = {"type": "object", "properties": {"cypher": {"type": "string"}},
              "required": ["cypher"], "additionalProperties": False}
T2C_SYS = (
    "ファーンライト株式会社の社内文書から作ったグラフ(Neo4j)に対する、読み取り専用のCypherを1つ書いてください。\n"
    + cypher.SCHEMA + "\n\n" + cypher.EXAMPLES +
    "\n\n- 質問に関係するノードを集め、name と chunks(出どころの本文のid)を必ずRETURNする\n"
    "- 名前の一致は name と aliases の両方を CONTAINS で見る\n"
    "- 基準日があれば valid_from / valid_to で絞る(null は期限なし)\n- LIMIT 50 を付ける"
)


def text2cypher(question, driver, tag="l19-t2c", as_of=None):
    """as_of を渡すと、Cypher を作る段にも基準日を見せる(講22 の時点の比較)。講19〜21 は渡さない。"""
    msg = f"質問: {question}" + (f"\n基準日: {as_of}" if as_of else "")
    cy = llm.chat_json([{"role": "system", "content": T2C_SYS}, {"role": "user", "content": msg}],
                       T2C_SCHEMA, tag=tag)["cypher"]
    rows, status = cypher.run(driver, cy)
    if status.startswith("error"):
        fix_msg = f"このCypherは実行時に失敗しました({status})。\n\n{cy}\n\nスキーマを見直し、書き直してください。\n\n{msg}"
        cy2 = llm.chat_json([{"role": "system", "content": T2C_SYS}, {"role": "user", "content": fix_msg}],
                            T2C_SCHEMA, tag=f"{tag}-retry")["cypher"]
        rows2, status2 = cypher.run(driver, cy2)
        cy, status, rows = cy2, status2, rows2
    return cy, status, rows


def ids_from_rows(rows, known_ids):
    ids = []
    for row in rows or []:
        for v in row.values():
            for x in (v if isinstance(v, list) else [v]):
                if isinstance(x, str) and x in known_ids and x not in ids:
                    ids.append(x)
    return ids


def rows_as_lines(rows):
    cut = lambda v: v[:120] if isinstance(v, str) else ([cut(x) for x in v][:8] if isinstance(v, list) else v)  # noqa: E731
    return [json.dumps({k: cut(v) for k, v in row.items() if k != "chunks"}, ensure_ascii=False) for row in (rows or [])][:40]


def run_one(qa, driver, index, bm25, texts_by_id, byid):
    q = qa["question"]
    hyb_ids = [c for c, _ in rrf(index.search(q, k=10, tag="l19-ask"), bm25.search(q, k=10), top=5)]
    vec_ids = [c for c, _ in index.search(q, k=5, tag="l19-ask")]
    out = {}
    for name, ids in (("vector", vec_ids), ("hybrid", hyb_ids)):
        res = answer(q, [index.by_id(c) for c in ids], tag=f"l19-answer-{name}",
                     asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
        out[name] = score_answer(qa, res["answer"])

    cy, status, rows = text2cypher(q, driver)
    gids = ids_from_rows(rows, set(byid))
    ids = (gids[:8] + [i for i in hyb_ids[:3] if i not in gids]) if gids else hyb_ids
    lines = rows_as_lines(rows)
    res = graphrag.answer_with_graph(q, lines, [byid[i] for i in ids if i in byid], tag="l19-answer-cypher",
                                     asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
    out["cypher+vector"] = score_answer(qa, res["answer"])
    out["cypher_status"] = status
    out["graph_chunks"] = len(gids)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args()

    uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    password = os.environ.get("NEO4J_PASSWORD", "password")
    driver = GraphDatabase.driver(uri, auth=(user, password))

    docs = load_docs(ROOT / "data" / "files" / "dirty")
    chunks = [c for d in docs for c in struct(d, 800)]
    index = VectorIndex(chunks, Embedder(LARGE), tag="l19-build")
    bm25 = BM25Index(chunks)
    texts_by_id = {c["id"]: c["text"] for c in chunks}
    byid = {c["id"]: c for c in chunks}

    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if qa["qtype"] == "enumerate"]
    if args.n:
        questions = questions[: args.n]

    mark = llm.cost_mark()
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(lambda qa: run_one(qa, driver, index, bm25, texts_by_id, byid), questions))
    driver.close()

    n = len(rows)
    for name in ("vector", "hybrid", "cypher+vector"):
        correct = sum(r[name]["correct"] for r in rows) / n
        kr = sum(r[name].get("key_recall", r[name]["correct"]) for r in rows) / n
        print(f"{name}: correct {correct:.3f}  key_recall {kr:.3f}")
    status_count = {}
    for r in rows:
        status_count[r["cypher_status"]] = status_count.get(r["cypher_status"], 0) + 1
    print(f"Cypherの状態(n={n}): {status_count}")
    print(llm.cost_line(mark))


if __name__ == "__main__":
    main()
