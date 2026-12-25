"""compare_embed.py の結果を1問ずつ見る(講06)。API のモデル(small・large)だけを扱う。
埋め込みはキャッシュから返るので費用は0。ruri は CPU で重いので、ここでは回さない。

使い方:
  python3 lessons/l06/look.py chunk Q1030               根拠を含むチャンク(見出し800字)の本文
  python3 lessons/l06/look.py rank Q1030 [--scale L]    small・large で根拠が何位か(上位10件まで)
  python3 lessons/l06/look.py moved [--scale L]         small → large で上位5件に入った・落ちた問
(先に compare_embed.py を同じ規模で回しておく)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct  # noqa: E402
from course.loader import load_questions  # noqa: E402
from course.score import norm  # noqa: E402
from course.search import Embedder, VectorIndex  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_embed import MODELS, docs_for, first_hit  # noqa: E402


def scale_arg():
    return sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"


def questions():
    return [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
            if qa.get("evidence") and qa.get("qtype") != "unanswerable"]


def chunks(scale):
    return [c for d in docs_for(scale) for c in struct(d, 800)]


def ranks(scale, name, qs):
    index = VectorIndex(chunks(scale), Embedder(MODELS[name]), tag=f"l06-{scale}-{name}-build")
    out = {}
    for qa in qs:
        hits = index.search(qa["question"], k=10, tag=f"l06-{scale}-{name}-ask")
        out[qa["qa_id"]] = (first_hit(qa["evidence"], [norm(index.by_id(cid)["text"]) for cid, _ in hits]), hits)
    return out


def cmd_chunk(qid):
    qa = next(q for q in questions() if q["qa_id"] == qid)
    quotes = [norm(e["quote"]) for e in qa["evidence"]]
    for c in chunks("S"):
        if any(q in norm(c["text"]) for q in quotes):
            print(f"--- {c['id']}({len(c['text'])}字)\n{c['text']}")


def cmd_rank(qid):
    scale = scale_arg()
    qa = next(q for q in questions() if q["qa_id"] == qid)
    print(f"{qid} [{qa['qtype']}] {qa['question']}")
    for name in ("small", "large"):
        r, hits = ranks(scale, name, [qa])[qid]
        print(f"  {name}: 根拠 {f'{r}位' if r else '上位10件に無い'}  上位3件 {', '.join(cid for cid, _ in hits[:3])}")


def cmd_moved():
    scale, qs = scale_arg(), questions()
    a, b = ranks(scale, "small", qs), ranks(scale, "large", qs)
    hit = lambda r: r is not None and r <= 5  # noqa: E731
    up = [q for q in qs if not hit(a[q["qa_id"]][0]) and hit(b[q["qa_id"]][0])]
    down = [q for q in qs if hit(a[q["qa_id"]][0]) and not hit(b[q["qa_id"]][0])]
    print(f"small → large(規模{scale}、{len(qs)}問): 上位5件に入った {len(up)}問 / 落ちた {len(down)}問")
    for name, lst in (("入った", up), ("落ちた", down)):
        for q in lst[:6]:
            ra, rb = a[q["qa_id"]][0], b[q["qa_id"]][0]
            print(f"  {name} {q['qa_id']} {ra or '圏外'}→{rb or '圏外'} {q['question'][:36]}")


def main():
    args = [a for i, a in enumerate(sys.argv[1:], 1) if a != "--scale" and sys.argv[i - 1] != "--scale"]
    {"chunk": cmd_chunk, "rank": cmd_rank, "moved": cmd_moved}[args[0]](*args[1:])


if __name__ == "__main__":
    main()
