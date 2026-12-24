"""検索と回答を分けて採点する(講03)。見本10本×開発用24問で、RAGなしと最小のRAGを比べる。
`my_questions.jsonl` (このフォルダに置く。`my_questions.jsonl.example` が雛形) があれば合わせて回す。

使い方:
  python3 lessons/l03/score.py
  python3 lessons/l03/score.py --judge     正解の語で不正解になった回答を、LLM でも採点し直す
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.loader import load_questions
from course.score import first_rank, judge, mrr, recall_at_k, score_answer

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"
MY_QUESTIONS = Path(__file__).parent / "my_questions.jsonl"


def load_all_questions():
    qs = load_questions(ROOT / "data" / "queries", split="dev")
    if MY_QUESTIONS.exists():
        qs += [json.loads(l) for l in MY_QUESTIONS.open(encoding="utf-8") if l.strip()]
    return qs


def gold_text(qa):
    if qa["answer"].get("text"):
        return qa["answer"]["text"]
    if qa["answer"].get("keys"):
        return " かつ ".join("/".join(alts) for alts in qa["answer"]["keys"])
    return "(資料に記載なし。断るのが正解)"


def main():
    use_judge = "--judge" in sys.argv
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    questions = load_all_questions()
    print(f"質問: {len(questions)}件")

    norag_ok, rag_ok, recalls, ranks, judged = 0, 0, [], [], []
    for qa in questions:
        # 質問者・基準日は、回答の段でだけ渡す(検索文には混ぜない)
        who = {"asker_profile": qa.get("asker_profile"), "as_of": qa.get("as_of")}
        norag = answer(qa["question"], chunks=None, tag="l03-norag", **who)
        s0 = score_answer(qa, norag["answer"])
        norag_ok += s0["correct"]

        hits = index.search(qa["question"], k=10, tag="l03-rag")
        chunks = [index.by_id(cid) for cid, _ in hits]
        rag = answer(qa["question"], chunks[:5], tag="l03-rag", **who)
        s1 = score_answer(qa, rag["answer"])
        rag_ok += s1["correct"]

        line = f"{qa['qa_id']} {qa['question'][:40]}"
        if qa.get("evidence"):
            quotes = [e["quote"] for e in qa["evidence"]]
            r = recall_at_k(quotes, chunks, k=5)
            if r is not None:
                recalls.append(r)
            ranks.append(first_rank(quotes, chunks))
            line += f"  [根拠 {f'{ranks[-1]}位' if ranks[-1] else '圏外'}]"
        if not s1["correct"]:
            line += f"\n    ← 不正解 (正解: {gold_text(qa)} / 回答: {rag['answer'][:60]!r})"
            if use_judge and "keys" in qa["answer"]:
                j = judge(qa["question"], gold_text(qa), rag["answer"], tag="l03-judge")
                judged.append(j["verdict"])
                line += f"\n    LLM の採点: {j['verdict']} ({j['reason'][:60]})"
        print(line)

    print()
    print(f"RAG なし: {norag_ok}/{len(questions)}")
    print(f"最小の RAG: {rag_ok}/{len(questions)}")
    if recalls:
        print(f"根拠の再現率@5 (平均): {sum(recalls) / len(recalls):.2f}")
        print(f"MRR@10 (根拠のある問): {mrr(ranks):.2f}")
    if judged:
        print(f"正解の語で不正解 → LLM の採点で correct: {judged.count('correct')}/{len(judged)}")


if __name__ == "__main__":
    main()
