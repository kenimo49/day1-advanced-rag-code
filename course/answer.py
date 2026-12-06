"""検索結果から、出典つきで答える(講02)。"""
from . import llm

ANSWER_SYS = (
    "あなたは社内文書について答えるアシスタントです。与えられた【資料】だけを根拠に、日本語で簡潔に答えてください。"
    "根拠にした資料の番号を [1] のように文末に付けてください。資料に書かれていないことは推測せず「資料に記載がありません」と答えてください。"
)
NORAG_SYS = "日本語で簡潔に答えてください。分からない場合は「分かりません」と答えてください。"


def build_context(chunks, limit_chars=6000):
    """チャンクを上から詰め、limit_chars を超えたら打ち切る。入ったチャンクの id も返す。"""
    parts, used, total = [], [], 0
    for c in chunks:
        if total + len(c["text"]) > limit_chars and used:
            break
        parts.append(f"[{len(used) + 1}] (出典: {c['doc']})\n{c['text']}")
        used.append(c["id"])
        total += len(c["text"])
    return "\n\n".join(parts), used


def answer(question, chunks=None, model="gpt-5.4-mini", tag="answer"):
    """chunks=None は RAG なし(講02で比べる相手)。"""
    if chunks is None:
        text = llm.chat([{"role": "system", "content": NORAG_SYS}, {"role": "user", "content": question}],
                        model=model, tag=tag)
        return {"answer": text, "context_ids": []}
    ctx, used = build_context(chunks)
    msg = f"【資料】\n{ctx}\n\n【質問】\n{question}"
    text = llm.chat([{"role": "system", "content": ANSWER_SYS}, {"role": "user", "content": msg}],
                    model=model, tag=tag)
    return {"answer": text, "context_ids": used}
