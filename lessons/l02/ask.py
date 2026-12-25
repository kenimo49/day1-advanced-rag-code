"""索引から近いチャンクを探し、出典つきで答える(講02)。

使い方:
  python3 lessons/l02/ask.py "質問文"
  python3 lessons/l02/ask.py --qid Q0001          開発用24問の1問を、その質問者・基準日つきで聞く
  python3 lessons/l02/ask.py "質問文" --asker "営業部の部長(職位区分2級)。本社勤務" --as-of 2025-11-15
  python3 lessons/l02/ask.py --qid Q0001 --show 10   検索の上位10件まで表示する(回答に渡すのは上位5件のまま)
  python3 lessons/l02/ask.py --qid Q0013 --no-rag    RAG なし(資料を渡さない)で答えさせて比べる
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.loader import load_questions

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"
DEFAULT_Q = "社員証忘れちゃいました。どこに言えばいいですか?"


def ask(question, k=5, show=5, asker=None, as_of=None, no_rag=False):
    print(f"質問: {question}")
    if asker or as_of:
        print(f"質問者: {asker or '-'} / 基準日: {as_of or '-'}")
    if no_rag:
        out = answer(question, chunks=None, tag="l02-norag", asker_profile=asker, as_of=as_of)
        print(f"回答(RAG なし): {out['answer']}")
        return out
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    hits = index.search(question, k=max(k, show), tag="l02-ask")
    chunks = [index.by_id(cid) for cid, _ in hits]
    # 質問者・基準日は検索文には混ぜず、回答の段でだけ渡す(講08 で理由を見る)
    out = answer(question, chunks[:k], tag="l02-ask", asker_profile=asker, as_of=as_of)
    print(f"回答: {out['answer']}")
    print(f"検索で見つけた上位チャンク(回答に渡したのは上位{k}件):")
    for rank, ((cid, score), c) in enumerate(zip(hits, chunks), 1):
        mark = " " if rank <= k else "-"
        print(f" {mark}{rank:>2}位 {score:.3f} {cid} {c['text'][:40].replace(chr(10), ' ')}...")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--qid", help="開発用24問の id (Q0001 など)。質問者・基準日も一緒に読む")
    ap.add_argument("--asker", help="質問者 (例: 営業部の部長(職位区分2級)。本社勤務)")
    ap.add_argument("--as-of", help="基準日 (例: 2025-11-15)")
    ap.add_argument("--show", type=int, default=5, help="検索結果を何位まで表示するか")
    ap.add_argument("--no-rag", action="store_true", help="資料を渡さずに答えさせる")
    a = ap.parse_args()

    question, asker, as_of = a.question, a.asker, a.as_of
    if a.qid:
        qa = {q["qa_id"]: q for q in load_questions(ROOT / "data" / "queries", split="dev")}[a.qid]
        question = question or qa["question"]
        asker, as_of = asker or qa["asker_profile"], as_of or qa["as_of"]
    ask(question or DEFAULT_Q, show=a.show, asker=asker, as_of=as_of, no_rag=a.no_rag)


if __name__ == "__main__":
    main()
