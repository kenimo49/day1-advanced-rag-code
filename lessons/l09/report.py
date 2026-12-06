"""測り直して、残った質問を見つける(講09)。素朴な RAG と改善後(hybrid+書き換え)の「回答の正解率」を、
質問の型(qtype)・汚れの種類(dirt)ごとに比べる。`--variant clean` で汚れなし版も測れる
(方法を変えた伸びと、汚れを無くした伸びのどちらが大きいかを見るため)。

rerank は含めない(ローカルモデルが要るので、動く環境がある場合は l07/l08 の結果に rerank を足して比べる)。

使い方: python3 lessons/l09/report.py [--scale S|L] [--variant dirty|clean]
"""
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.chunk import fixed, struct
from course.loader import load_docs, load_questions
from course.score import score_answer
from course.search import BM25Index, Embedder, VectorIndex, rrf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l08"))
from rewrite import rewrite2  # noqa: E402

LARGE, SMALL = "text-embedding-3-large", "text-embedding-3-small"


def docs_for(variant, scale):
    docs = load_docs(ROOT / "data" / "files" / variant)
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / f"{variant}_add")
    return docs


def run(docs, questions, improved, tag):
    """improved=False: fixed500+small+vector+そのまま回答(素朴)。
    improved=True: struct800+large+hybrid+書き換え(指示を直した版)。
    各問を検索→回答→採点まで流し、正解の語採点の結果 (score_answer) を返す。
    """
    if improved:
        chunks = [c for d in docs for c in struct(d, 800)]
        index = VectorIndex(chunks, Embedder(LARGE), tag=f"{tag}-build")
        bm25 = BM25Index(chunks)

        def pipeline(qa):
            q = rewrite2(qa["question"])
            ids = [c for c, _ in rrf(index.search(q, k=10, tag=f"{tag}-ask"), bm25.search(q, k=10), top=5)]
            chunks_ = [index.by_id(cid) for cid in ids]
            out = answer(qa["question"], chunks_, tag=f"{tag}-answer")
            return score_answer(qa, out["answer"])
    else:
        chunks = [c for d in docs for c in fixed(d, 500)]
        index = VectorIndex(chunks, Embedder(SMALL), tag=f"{tag}-build")

        def pipeline(qa):
            hits = index.search(qa["question"], k=5, tag=f"{tag}-ask")
            chunks_ = [index.by_id(cid) for cid, _ in hits]
            out = answer(qa["question"], chunks_, tag=f"{tag}-answer")
            return score_answer(qa, out["answer"])

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(pipeline, questions))


def breakdown(questions, scores):
    by_type, by_dirt = defaultdict(list), defaultdict(list)
    for qa, s in zip(questions, scores):
        by_type[qa["qtype"]].append(s["correct"])
        for d in qa.get("dirt", []):
            by_dirt[d].append(s["correct"])
    rate = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    return {t: f"{sum(v)}/{len(v)} ({rate(v):.1%})" for t, v in sorted(by_type.items())}, \
           {t: f"{sum(v)}/{len(v)} ({rate(v):.1%})" for t, v in sorted(by_dirt.items())}


def main():
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    variant = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "dirty"

    docs = docs_for(variant, scale)
    questions = load_questions(ROOT / "data" / "queries", split="test")
    print(f"規模{scale}・{variant}版: 文書{len(docs)}件、質問{len(questions)}件", file=sys.stderr)

    naive = run(docs, questions, improved=False, tag=f"l09-{variant}{scale}-naive")
    better = run(docs, questions, improved=True, tag=f"l09-{variant}{scale}-better")

    n = len(questions)
    rate = lambda scores: sum(s["correct"] for s in scores) / n  # noqa: E731
    print(f"\n素朴な RAG: {sum(s['correct'] for s in naive)}/{n} ({rate(naive):.1%})")
    print(f"改善後(hybrid+書き換え、rerankなし): {sum(s['correct'] for s in better)}/{n} ({rate(better):.1%})")

    t1, d1 = breakdown(questions, naive)
    t2, d2 = breakdown(questions, better)
    print("\n| 質問の型 | 素朴 | 改善後 |")
    for t in t1:
        print(f"| {t} | {t1[t]} | {t2.get(t, '-')} |")
    print("\n| 汚れ | 素朴 | 改善後 |")
    for d in d1:
        print(f"| {d} | {d1[d]} | {d2.get(d, '-')} |")


if __name__ == "__main__":
    main()
