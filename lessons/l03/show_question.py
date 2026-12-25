"""評価の質問を1問だけ、項目ごとに表示する(講03)。採点の中身(根拠が何位か・正解の語のどれが入ったか)も見る。

使い方:
  python3 lessons/l03/show_question.py Q0002            質問の項目だけを表示する(API を呼ばない)
  python3 lessons/l03/show_question.py Q0006 --score    最小の RAG で答えさせ、採点の中身まで表示する

--score は score.py と同じ呼び方をするので、score.py を先に回していればキャッシュから返る(費用 0)。
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.score import first_rank, has, norm, recall_at_k, score_answer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import load_all_questions  # noqa: E402

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"


def show(qa):
    print(f"id      : {qa['qa_id']}")
    print(f"質問    : {qa['question']}")
    print(f"質問者  : {qa.get('asker_profile') or '-'}")
    print(f"基準日  : {qa.get('as_of') or '-'}")
    print(f"型      : {qa.get('qtype', '-')}")
    print(f"汚れ    : {', '.join(qa.get('dirt') or []) or '-'}")
    keys = qa["answer"].get("keys")
    if keys:
        print("正解の語: (外側はすべて要る。[ ] の中はどれか1つでよい)")
        for alts in keys:
            print(f"  - [{' / '.join(alts)}]")
        for alts in qa["answer"].get("stale") or []:
            print(f"版違い  : [{' / '.join(alts)}]  (正解の語がそろわず、これが入っていたら「違う版の値で答えた」)")
    else:
        print("正解の語: なし (資料に答えが無い質問。断れば正解)")
    for e in qa.get("evidence") or []:
        print(f"根拠    : {e['doc_id']}「{e['quote']}」")


def score(qa):
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    hits = index.search(qa["question"], k=10, tag="l03-rag")
    chunks = [index.by_id(cid) for cid, _ in hits]
    who = {"asker_profile": qa.get("asker_profile"), "as_of": qa.get("as_of")}
    out = answer(qa["question"], chunks[:5], tag="l03-rag", **who)
    print()
    print(f"回答    : {out['answer']}")
    s = score_answer(qa, out["answer"])
    print(f"採点    : {'正解' if s['correct'] else '不正解'}"
          + (f" / 正解の語の再現率 {s['key_recall']:.2f}" if "key_recall" in s else "")
          + (" / 違う版の値で答えた" if s.get("stale") else ""))
    a = norm(out["answer"])
    for alts in qa["answer"].get("keys") or []:
        print(f"  {'○' if has(a, alts) else '×'} [{' / '.join(alts)}]")
    quotes = [e["quote"] for e in qa.get("evidence") or []]
    if quotes:
        print("根拠の順位 (上位10件のうち、その一節を含むチャンクが最初に出た位置):")
        for q in quotes:
            r = first_rank([q], chunks)
            print(f"  {f'{r}位' if r else '圏外'}「{q}」")
        print(f"根拠の再現率@5: {recall_at_k(quotes, chunks, k=5):.2f} / 最初の根拠: "
              f"{(str(first_rank(quotes, chunks)) + '位') if first_rank(quotes, chunks) else '圏外'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qid")
    ap.add_argument("--score", action="store_true", help="最小の RAG で答えさせ、採点の中身まで出す")
    a = ap.parse_args()
    qa = {q["qa_id"]: q for q in load_all_questions()}[a.qid]
    show(qa)
    if a.score:
        score(qa)


if __name__ == "__main__":
    main()
