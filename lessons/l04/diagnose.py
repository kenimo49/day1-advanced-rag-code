"""素朴な RAG (fixed500 + small + 上位5件) を規模Lの401問で回し、間違えた問の止まった場所を数える(講04)。

使い方: python3 lessons/l04/diagnose.py
"""
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.diagnose import locate
from course.loader import load_docs, load_questions
from course.score import score_answer

INDEX_PATH = ROOT / "cache" / "l04_index_l.pkl"


def main():
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    chunks_by_id = {c["id"]: c for c in index.chunks}
    docs = load_docs(ROOT / "data" / "files" / "dirty") + load_docs(ROOT / "data" / "files" / "dirty_add")
    doc_texts = {d["doc_id"]: d["text"] for d in docs}

    questions = load_questions(ROOT / "data" / "queries", split="test")
    print(f"質問(規模L、test): {len(questions)}件")

    ok, stale_n = 0, 0
    stages = Counter()
    for i, qa in enumerate(questions):
        hits30 = index.search(qa["question"], k=30, tag="l04-diag")
        ranked_ids = [cid for cid, _ in hits30]
        chunks = [chunks_by_id[cid] for cid in ranked_ids[:5]]
        out = answer(qa["question"], chunks, tag="l04-diag")
        s = score_answer(qa, out["answer"])
        ok += s["correct"]
        stale_n += s.get("stale", False)
        if not s["correct"] and qa.get("evidence"):
            stage = locate(qa["evidence"], doc_texts, chunks_by_id, ranked_ids, out["context_ids"], s["correct"], k=5)
            stages[stage] += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(questions)} 件 ... 正解 {ok}")

    print()
    print(f"素朴な RAG: {ok}/{len(questions)} ({ok / len(questions):.1%})")
    print(f"古い版の値で答えた: {stale_n}")
    print()
    print("止まった場所(不正解のみ、根拠ありの問):")
    for st, n in stages.most_common():
        print(f"  {st}: {n}")


if __name__ == "__main__":
    main()
