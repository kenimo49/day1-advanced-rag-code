"""検索と回答を分けて採点する(講03)。見本10本×開発用24問で、RAGなしと最小のRAGを比べる。
`my_questions.jsonl` (このフォルダに置く。`my_questions.jsonl.example` が雛形) があれば合わせて回す。

使い方: python3 lessons/l03/score.py
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.loader import load_questions
from course.score import recall_at_k, score_answer

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"
MY_QUESTIONS = Path(__file__).parent / "my_questions.jsonl"


def load_all_questions():
    qs = load_questions(ROOT / "data" / "queries", split="dev")
    if MY_QUESTIONS.exists():
        qs += [json.loads(l) for l in MY_QUESTIONS.open(encoding="utf-8") if l.strip()]
    return qs


def main():
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    questions = load_all_questions()
    print(f"質問: {len(questions)}件")

    norag_ok, rag_ok, recalls = 0, 0, []
    for qa in questions:
        if qa["answer"].get("text"):
            gold = qa["answer"]["text"]
        elif qa["answer"].get("keys"):
            gold = " / ".join(qa["answer"]["keys"][0])
        else:
            gold = "(資料に記載なし。断るのが正解)"

        norag = answer(qa["question"], chunks=None, tag="l03-norag")
        s0 = score_answer(qa, norag["answer"])
        norag_ok += s0["correct"]

        hits = index.search(qa["question"], k=5, tag="l03-rag")
        chunks = [index.by_id(cid) for cid, _ in hits]
        rag = answer(qa["question"], chunks, tag="l03-rag")
        s1 = score_answer(qa, rag["answer"])
        rag_ok += s1["correct"]

        if qa.get("evidence"):
            r = recall_at_k([e["quote"] for e in qa["evidence"]], chunks, k=5)
            if r is not None:
                recalls.append(r)

        mark = "" if s1["correct"] else f"  ← 不正解 (正解: {gold!r} / 回答: {rag['answer'][:60]!r})"
        print(f"{qa['qa_id']} {qa['question'][:40]}{mark}")

    print()
    print(f"RAG なし: {norag_ok}/{len(questions)}")
    print(f"最小の RAG: {rag_ok}/{len(questions)}")
    if recalls:
        print(f"根拠の再現率@5 (平均): {sum(recalls) / len(recalls):.2f}")


if __name__ == "__main__":
    main()
