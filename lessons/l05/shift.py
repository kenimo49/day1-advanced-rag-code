"""文書が改定されると、チャンクの切れ目がずれるかを見る(講05)。API は使わない。

講22 と同じ改定(lessons/l22/update.py の EDITS のうち旅費規程 D02 の3か所)を、
汚れなし版の旅費規程に当てる。改定の前と後でチャンクを切り、同じ id のチャンクの本文が
同じままか・変わったかを、切り方ごとに数える。

使い方: python3 lessons/l05/shift.py [--show 固定500字]   (--show でその切り方の id ごとの結果も出す)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lessons" / "l22"))

from course.chunk import fixed, struct  # noqa: E402
from course.loader import load_docs  # noqa: E402
from update import EDITS  # noqa: E402  講22 と同じ改定

CUTS = [("固定500字", fixed, 500), ("固定800字", fixed, 800), ("見出し800字", struct, 800)]


def revise(doc):
    t = doc["text"]
    for doc_id, old, new in EDITS:
        if doc_id == doc["doc_id"]:
            assert t.count(old) == 1, old
            t = t.replace(old, new)
    return dict(doc, text=t)


def main():
    v1 = load_docs(ROOT / "data" / "files" / "clean", doc_ids={"D02"})[0]
    v2 = revise(v1)
    edits = [e for e in EDITS if e[0] == "D02"]
    print(f"旅費規程(D02、汚れなし版) {len(v1['text'])}字 → 改定後 {len(v2['text'])}字(改定{len(edits)}か所)")
    for old, new in ((o, n) for _, o, n in edits):
        print(f"  {old[:20]!r} → {new[:28]!r}")
    print()
    show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
    print("| 切り方 | 改定前 | 改定後 | 同じ id で本文も同じ | 同じ id で本文が変わった | 増えた id |")
    print("|---|---:|---:|---:|---:|---:|")
    detail = []
    for label, fn, size in CUTS:
        c1 = {c["id"]: c["text"] for c in fn(v1, size)}
        c2 = {c["id"]: c["text"] for c in fn(v2, size)}
        same = [i for i in c2 if c1.get(i) == c2[i]]
        changed = [i for i in c2 if i in c1 and c1[i] != c2[i]]
        added = [i for i in c2 if i not in c1]
        print(f"| {label} | {len(c1)} | {len(c2)} | {len(same)} | {len(changed)} | {len(added)} |")
        if label == show:
            for i in c2:
                mark = "同じ" if i in same else ("変わった" if i in changed else "増えた")
                before = c1.get(i, "").replace("\n", " ")[:24]
                after = c2[i].replace("\n", " ")[:24]
                detail.append(f"  {i:<8} {mark:<5} 前: {before:<24}  後: {after}")
    if detail:
        print(f"\n{show} の id ごと(本文の先頭24字)")
        print("\n".join(detail))


if __name__ == "__main__":
    main()
