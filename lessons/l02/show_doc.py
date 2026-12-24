"""1本の文書から取り出したテキストと、500字で切った境目を見る(講02)。API は呼ばない。

使い方:
  python3 lessons/l02/show_doc.py D04              取り出したテキストを全部表示する
  python3 lessons/l02/show_doc.py D05 --chunks     500字で切ったチャンクごとに、頭と終わりを表示する
  python3 lessons/l02/show_doc.py D05 --chunks --size 300
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import fixed
from course.loader import load_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc_id")
    ap.add_argument("--chunks", action="store_true", help="チャンクの境目を表示する")
    ap.add_argument("--size", type=int, default=500)
    a = ap.parse_args()
    doc = load_docs(ROOT / "data" / "files" / "dirty", doc_ids={a.doc_id})[0]
    print(f"{doc['doc_id']} {doc['file']} {len(doc['text'])}字")
    if not a.chunks:
        print(doc["text"])
        return
    cs = fixed(doc, a.size)
    print(f"{a.size}字で切ると {len(cs)}チャンク")
    for c in cs:
        t = c["text"].replace("\n", " ")
        print(f"--- {c['id']} ({len(c['text'])}字)")
        print(f"  頭  : {t[:40]}")
        print(f"  終わり: {t[-40:]}")


if __name__ == "__main__":
    main()
