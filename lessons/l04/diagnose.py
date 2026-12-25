"""素朴な RAG (fixed500 + small + 上位5件) を規模Lの401問で回し、間違えた問の止まった場所を数える(講04)。

使い方: python3 lessons/l04/diagnose.py [--scale S|L] [--norag]   (先に ingest.py で同じ規模の索引を作る。--norag で RAG なしの正答率も出す)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import INDEX_PATHS, docs_for  # noqa: E402



def main():
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    with open(INDEX_PATHS[scale], "rb") as f:
        index = pickle.load(f)
    chunks_by_id = {c["id"]: c for c in index.chunks}
    docs = docs_for(scale)
    doc_texts = {d["doc_id"]: d["text"] for d in docs}

    questions = load_questions(ROOT / "data" / "queries", split="test")
    print(f"質問(規模{scale}、test): {len(questions)}件")

    use_norag = "--norag" in sys.argv
    ok, stale_n, norag_ok = 0, 0, 0
    stages, stale_stage = Counter(), Counter()
    dirt_n, dirt_ok = Counter(), Counter()
    for i, qa in enumerate(questions):
        hits30 = index.search(qa["question"], k=30, tag="l04-diag")
        ranked_ids = [cid for cid, _ in hits30]
        chunks = [chunks_by_id[cid] for cid in ranked_ids[:5]]
        # 質問者・基準日は回答の段でだけ渡す(講03と同じ)
        out = answer(qa["question"], chunks, tag="l04-diag", asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
        s = score_answer(qa, out["answer"])
        ok += s["correct"]
        if use_norag:
            nr = answer(qa["question"], None, tag="l04-norag", asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
            norag_ok += score_answer(qa, nr["answer"])["correct"]
        stale_n += s.get("stale", False)
        for d in (qa.get("dirt") or ["(タグなし)"]):
            dirt_n[d] += 1
            dirt_ok[d] += s["correct"]
        if not s["correct"] and qa.get("evidence"):
            stage = locate(qa["evidence"], doc_texts, chunks_by_id, ranked_ids, out["context_ids"], s["correct"], k=5)
            stages[stage] += 1
            if s.get("stale"):
                stale_stage[stage] += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(questions)} 件 ... 正解 {ok}")

    print()
    if use_norag:
        print(f"RAG なし: {norag_ok}/{len(questions)} ({norag_ok / len(questions):.1%})")
    print(f"素朴な RAG: {ok}/{len(questions)} ({ok / len(questions):.1%})")
    print(f"古い版の値で答えた: {stale_n}")
    print()
    print("止まった場所(不正解のみ、根拠ありの問):")
    for st, n in stages.most_common():
        print(f"  {st}: {n}")
    print()
    print("古い版の値で答えた問の、止まった場所:")
    for st, n in stale_stage.most_common():
        print(f"  {st}: {n}")
    print()
    print("汚れのタグごとの正答率(1問に複数のタグが付くことがある。問数が少ないタグは1問で大きく動く):")
    for d, n in dirt_n.most_common():
        print(f"  {d}: {dirt_ok[d]}/{n} ({dirt_ok[d] / n:.1%})")


if __name__ == "__main__":
    main()
