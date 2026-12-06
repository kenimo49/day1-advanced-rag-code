"""索引から近いチャンクを探し、出典つきで答える(講02)。

使い方: python3 lessons/l02/ask.py "質問文"
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer

INDEX_PATH = ROOT / "cache" / "l02_index.pkl"


def ask(question, k=5):
    with open(INDEX_PATH, "rb") as f:
        index = pickle.load(f)
    hits = index.search(question, k=k, tag="l02-ask")
    chunks = [index.by_id(cid) for cid, _ in hits]
    out = answer(question, chunks, tag="l02-ask")
    print(f"質問: {question}")
    print(f"回答: {out['answer']}")
    print("検索で見つけた上位チャンク:")
    for (cid, score), c in zip(hits, chunks):
        print(f"  {score:.3f} {cid} {c['text'][:40].replace(chr(10), ' ')}...")
    return out


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "社員証を忘れちゃいました。どこに言えばいいですか?"
    ask(q)
