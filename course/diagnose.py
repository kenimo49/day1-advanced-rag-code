"""講04 切り分けの道具: 間違えた質問の原因が、どこで止まったかを判定する。

1 文書     : 根拠が文書に無い (汚れ・版違いなど)
2 チャンク  : 根拠がチャンクの境目で切れている
3 埋め込み  : 根拠のチャンクが上位30件にも来ない
4 順位     : 上位30件には来るが、上位k件に入らない
5 コンテキスト: 上位k件に入ったが、文字数の上限でコンテキストから落ちた
6 LLM      : コンテキストに根拠があるのに答えを間違えた

(← ragkit/diagnose.py, s15/diagnose.py)
"""
from .score import norm

STAGES = ["document", "chunk", "embedding", "rank", "context", "llm", "ok"]


def locate(evidence, doc_texts, chunks, ranked_ids, context_ids, correct, k=5):
    """evidence: qa["evidence"] (doc_id・quote のリスト)。doc_texts: {doc_id: 文書全文}。
    chunks: {chunk_id: チャンク dict}。ranked_ids: 検索の上位30件のチャンクid(埋め込み検索などで広めに取る)。
    context_ids: 回答生成に実際に渡したチャンクid。correct: 正解の語採点の結果(bool)。
    根拠ごとに判定し、いちばん手前で止まった場所を返す。
    """
    worst = "ok"
    for ev in evidence:
        pid, e = ev["doc_id"], norm(ev["quote"])
        if e not in norm(doc_texts.get(pid, "")):
            st = "document"
        else:
            holders = [c for c in chunks.values() if c["doc"] == pid and e in norm(c["text"])]
            if not holders:
                st = "chunk"
            else:
                ids = {c["id"] for c in holders}
                pos = next((i + 1 for i, cid in enumerate(ranked_ids) if cid in ids), None)
                if pos is None:
                    st = "embedding"
                elif pos > k:
                    st = "rank"
                elif not ids & set(context_ids):
                    st = "context"
                else:
                    st = "ok"
        if STAGES.index(st) < STAGES.index(worst):
            worst = st
    if worst == "ok" and not correct:
        worst = "llm"
    return worst
