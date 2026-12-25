"""検索の道具3つ(講20)。l17〜l19の実装を、エージェント(agent.py)・ルール振り分け(router.py)の
両方から呼べる形にまとめたもの。道具ごとに、答え・使ったチャンクの出どころ・費用(概算)を返す。
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import graphrag, llm  # noqa: E402
from course.answer import answer  # noqa: E402
from course.search import rrf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l19"))
from text2cypher import ids_from_rows, rows_as_lines, text2cypher  # noqa: E402

TOOLS = {
    "vector": "質問の文章に近い段落をベクトル検索で5件探して答える。単純な一問一答に向く",
    "hybrid": "ベクトル検索とキーワード検索(BM25)を組み合わせて5件探して答える。言い換えや固有名詞の多い質問に向く",
    "cypher": "質問からグラフへのCypherを作って引き、見つかったノードの出どころの本文も渡して答える。"
              "「全部」「漏れなく」のような網羅する質問、基準日で値が変わる質問に向く",
}


def use(method, qa, driver, index, bm25, byid, seed_key=""):
    """method: 'vector' | 'hybrid' | 'cypher'。戻り値: (answerの辞書, 掛かった秒数)。

    seed_key は最後の回答生成だけに効く(講21: 同じ質問を2回目も実際に答え直させる)。
    質問者・基準日(qa の asker_profile・as_of)は、講09 と同じく回答の段でだけ渡す。
    """
    q = qa["question"]
    who = {"asker_profile": qa.get("asker_profile"), "as_of": qa.get("as_of")}
    t0 = time.time()
    if method == "vector":
        ids = [c for c, _ in index.search(q, k=5, tag="l20-ask")]
        res = answer(q, [byid[i] for i in ids], tag="l20-answer-vector", seed_key=seed_key, **who)
    elif method == "hybrid":
        ids = [c for c, _ in rrf(index.search(q, k=10, tag="l20-ask"), bm25.search(q, k=10), top=5)]
        res = answer(q, [byid[i] for i in ids], tag="l20-answer-hybrid", seed_key=seed_key, **who)
    elif method == "cypher":
        hyb_ids = [c for c, _ in rrf(index.search(q, k=10, tag="l20-ask"), bm25.search(q, k=10), top=5)]
        cy, status, rows = text2cypher(q, driver, tag="l20-t2c")
        gids = ids_from_rows(rows, set(byid))
        ids = (gids[:8] + [i for i in hyb_ids[:3] if i not in gids]) if gids else hyb_ids
        res = graphrag.answer_with_graph(q, rows_as_lines(rows), [byid[i] for i in ids if i in byid],
                                         tag="l20-answer-cypher", seed_key=seed_key, **who)
    else:
        raise ValueError(method)
    return res, time.time() - t0
