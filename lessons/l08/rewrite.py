"""質問を書き換えて検索しよう(講08)。hybrid(struct800+large)をベースに、書き換え・HyDE・分解・
質問者と基準日を足す、の5通りを比べる。指示の書き方で効くか逆効果かが分かれる点に注意。

使い方: python3 lessons/l08/rewrite.py [--scale S|L|both] [--sample N]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course import llm
from course.score import norm
from course.search import BM25Index, Embedder, VectorIndex, rrf

LARGE = "text-embedding-3-large"
CO = "ファーンライト株式会社 (IT 企業) の社内規程・業務マニュアル・社内ポータルのお知らせ"


def rewrite(q):
    """最初の指示: 資料の種類名を検索文に足してしまい、逆効果になることがある例。"""
    return llm.chat([{"role": "system", "content": f"{CO}を検索するための検索文に書き換えてください。"
                      "口語や略称は、規程で使われそうな正式な言葉にしてください。検索文だけを1行で返してください。"},
                     {"role": "user", "content": q}], tag="l08-rewrite").strip()


def rewrite2(q):
    """指示を直したもの: 資料の種類名を足さない、条件(金額・日付・場所・役職)を残す、1文で返す。"""
    return llm.chat([{"role": "system", "content": "社員の質問を、会社の規程や手順書の書き方に近い1文に言い直してください。"
                      "口語や略称は正式な言い方にし、質問に含まれる金額・日付・場所・役職などの条件はすべて残してください。"
                      "質問にない語(資料の種類名など)は足さないでください。言い直した1文だけを返してください。"},
                     {"role": "user", "content": q}], tag="l08-rewrite2").strip()


def hyde(q):
    return llm.chat([{"role": "system", "content": f"{CO}に書かれていそうな、質問への答えの一節を3〜4文で書いてください。正確でなくてかまいません。"},
                     {"role": "user", "content": q}], tag="l08-hyde").strip()


DECOMP_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
                "required": ["queries"], "additionalProperties": False}


def decompose(q):
    r = llm.chat_json([{"role": "system", "content": f"質問に答えるために{CO}で調べる必要がある事柄を、1〜3個の短い検索文に分けてください。"
                        "1つで足りるなら1個でかまいません。"},
                       {"role": "user", "content": q}], DECOMP_SCHEMA, tag="l08-decomp")
    return r["queries"][:3] or [q]


def persona(qa):
    return f"{qa['question']} (質問者: {qa.get('asker_profile', '')}。基準日: {qa['as_of']})"


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def first_hit(evidence, chunk_texts_norm):
    quotes = [norm(e["quote"]) for e in evidence]
    for i, t in enumerate(chunk_texts_norm):
        if any(q in t for q in quotes):
            return i + 1
    return None


def hybrid_search(index, bm25, q, k=10, tag="l08"):
    rankings = [index.search(q, k=k, tag=f"{tag}-ask"), bm25.search(q, k=k)]
    return [c for c, _ in rrf(*rankings, top=k)]


def measure(index, bm25, questions, method, k=10, tag="l08", reranker=None):
    texts_by_id = {c["id"]: c["text"] for c in index.chunks}

    def rank(qa):
        if method == "hybrid":
            ids = hybrid_search(index, bm25, qa["question"], k, tag)
        elif method == "decompose":
            sub_ids = [hybrid_search(index, bm25, s, k, tag) for s in decompose(qa["question"])]
            ids = [c for c, _ in rrf(*[[(c, 0) for c in s] for s in sub_ids], top=k)]
        elif method == "persona":
            ids = hybrid_search(index, bm25, persona(qa), k, tag)
        elif method == "hyde":
            # 仮の答えは文書に似せた文なので、ベクトル検索にだけ使う。BM25 は元の質問で引く
            # (仮の答えが作った数字や語で BM25 が外れないように)
            rankings = [index.search(hyde(qa["question"]), k=k, tag=f"{tag}-ask"), bm25.search(qa["question"], k=k)]
            ids = [c for c, _ in rrf(*rankings, top=k)]
        else:
            fn = {"rewrite": rewrite, "rewrite2": rewrite2}[method]
            ids = hybrid_search(index, bm25, fn(qa["question"]), k, tag)
        if reranker:
            ids = [c for c, _ in reranker.rerank(qa["question"], [(c, 0) for c in ids], texts_by_id, top=k)]
        return [norm(texts_by_id[cid]) for cid in ids]

    with ThreadPoolExecutor(1 if reranker else 8) as ex:
        ranked = list(ex.map(rank, questions))
    firsts = [first_hit(qa["evidence"], texts) for qa, texts in zip(questions, ranked)]
    n = len(firsts)
    return {"hit1": sum(1 for f in firsts if f == 1) / n, "hit5": sum(1 for f in firsts if f and f <= 5) / n}


def main():
    scale_arg = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "both"
    scales = ["S", "L"] if scale_arg == "both" else [scale_arg]
    sample = int(sys.argv[sys.argv.index("--sample") + 1]) if "--sample" in sys.argv else None
    with_rerank = "--rerank" in sys.argv
    reranker = None
    if with_rerank:
        from course.search import Reranker
        reranker = Reranker()

    methods = ["hybrid", "rewrite", "rewrite2", "hyde", "decompose", "persona"]
    rerank_methods = ["hybrid", "rewrite2", "decompose"]  # rerank のあとの伸びしろを見る3つ

    rows = {}
    for scale in scales:
        docs = docs_for(scale)
        chunks = []
        for d in docs:
            chunks += struct(d, 800)
        index = VectorIndex(chunks, Embedder(LARGE), tag=f"l08-{scale}-build")
        bm25 = BM25Index(chunks)
        questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                     if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
        if sample:
            questions = questions[:sample]
        print(f"# 規模{scale}: チャンク{len(chunks)}件、質問{len(questions)}件", file=sys.stderr)
        for method in methods:
            r = measure(index, bm25, questions, method, tag=f"l08-{scale}-{method}")
            rows[(scale, method)] = r
            print(f"  {method}: hit1={r['hit1']:.3f} hit5={r['hit5']:.3f}", file=sys.stderr)
        if with_rerank:
            for method in rerank_methods:
                r = measure(index, bm25, questions, method, tag=f"l08-{scale}-{method}-rr", reranker=reranker)
                rows[(scale, method + "+rerank")] = r
                print(f"  {method}+rerank: hit1={r['hit1']:.3f} hit5={r['hit5']:.3f}", file=sys.stderr)
            reranker.save()

    all_methods = methods + ([m + "+rerank" for m in rerank_methods] if with_rerank else [])
    print("| 方法 | " + " | ".join(f"{s} 上位1件 | {s} 上位5件" for s in scales) + " |")
    for method in all_methods:
        row = [method]
        for s in scales:
            r = rows[(s, method)]
            row += [f"{r['hit1']:.3f}", f"{r['hit5']:.3f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
