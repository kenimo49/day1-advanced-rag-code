"""採点(講03)。検索は根拠の文字列が取れたか、回答は正解の語が含まれるかで測る。

正解の語による採点には限界がある(言い回しの違いで誤判定する)。そこを補うのが judge() の LLM 採点。
(← Fernlight-RAG-Bench-ja `bench/score.py` を簡略化)
"""
import re
import unicodedata

from . import llm

ABSTAIN = ["記載がない", "記載されていない", "記載はない", "分からない", "わからない", "見当たらない", "含まれていない",
           "確認できない", "提供されていない", "定められていない", "決まっていない", "定めはない", "規定はない",
           "書かれていない", "情報がない", "情報はない", "未定"]


def norm(s):
    """丁寧形を普通形にそろえ、数字の表記ゆれを吸収してから比べる。"""
    s = unicodedata.normalize("NFKC", str(s or ""))
    s = s.replace("**", "").replace("〜", "~").replace("～", "~")
    for a, b in (("ございません", "ない"), ("ありません", "ない"), ("あります", "ある"),
                 ("りません", "らない"), ("ります", "る"), ("ません", "ない"), ("ます", "る")):
        s = s.replace(a, b)
    s = re.sub(r"(\d),(?=\d{3})", r"\1", s)  # 20,800 → 20800
    return re.sub(r"[\s|、]", "", s)


def has(text, alts):
    return any(norm(a) in text for a in alts)


def score_answer(qa, ans):
    """正解の語がすべて含まれるか。enumerate 型はキーの再現率も返す。stale は古い版の値で答えたか。"""
    a = norm(ans)
    if "keys" not in qa["answer"]:
        return {"correct": has(a, ABSTAIN), "stale": False}
    hit = [has(a, alts) for alts in qa["answer"]["keys"]]
    ok = all(hit)
    stale = (not ok) and any(has(a, alts) for alts in qa["answer"].get("stale", []))
    return {"correct": ok, "stale": stale, "key_recall": sum(hit) / len(hit)}


def first_rank(evidence_quotes, retrieved_chunks):
    """根拠の文字列のどれかを含むチャンクが、最初に出てくる順位 (1始まり)。無ければ None。"""
    quotes = [norm(q) for q in evidence_quotes]
    for i, c in enumerate(retrieved_chunks):
        t = norm(c["text"])
        if any(q in t for q in quotes):
            return i + 1
    return None


def mrr(ranks):
    """平均逆順位。1位なら1、2位なら1/2、見つからなければ0として平均する。"""
    return sum(1 / r if r else 0 for r in ranks) / len(ranks) if ranks else None


def recall_at_k(evidence_quotes, retrieved_chunks, k=5):
    """根拠の文字列のうち、上位k件のどこかに入っている割合。"""
    texts = [norm(c["text"]) for c in retrieved_chunks[:k]]
    found = [any(norm(q) in t for t in texts) for q in evidence_quotes]
    return sum(found) / len(found) if found else None


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "partial", "wrong", "abstain"]},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}

JUDGE_SYS = (
    "あなたは採点者です。【質問】に対する【回答】が【正解】と同じ内容かを判定します。\n"
    "- correct: 正解の要点をすべて含み、矛盾する誤りがない (言い回しの違いは問わない)\n"
    "- partial: 要点の一部だけ合っている、または余計な誤りが混ざる\n"
    "- wrong: 要点が合っていない、または正解と矛盾する\n"
    "- abstain: 「分からない」「資料に記載がない」など答えていない\n"
    "reason に短く理由を書いてから verdict を出してください。"
)


def judge(question, gold, ans, model="gpt-5.4", tag="judge"):
    """正解の語による採点を補う、LLM による採点(講03: 言い回しが違うだけで不正解になる例を直す)。"""
    msg = f"【質問】\n{question}\n\n【正解】\n{gold}\n\n【回答】\n{ans}"
    return llm.chat_json([{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": msg}],
                         JUDGE_SCHEMA, model=model, tag=tag)
