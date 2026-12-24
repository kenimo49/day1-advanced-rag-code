"""chunk_compare.py の結果を1問ずつ・1文書ずつ見る(講05)。埋め込みはキャッシュから返るので費用は0。

使い方:
  python3 lessons/l05/look.py chunks D02 [見出し800字]          1文書のチャンクを、1行目と字数で並べる
  python3 lessons/l05/look.py rank Q1006 [--scale L]           1問の根拠が、切り方ごとに何位か
  python3 lessons/l05/look.py moved 固定500字 固定800字 [--scale L]   上位5件に入った・落ちた問
  python3 lessons/l05/look.py by 型 [--scale L]                 質問の型ごとの上位5件
  python3 lessons/l05/look.py by 汚れ [--scale L]               汚れのタグごとの上位5件
(先に chunk_compare.py を同じ規模で回しておく)
"""
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.loader import load_questions  # noqa: E402
from course.score import norm  # noqa: E402
from course.search import Embedder, VectorIndex  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chunk_compare import CONFIGS, docs_for, first_hit  # noqa: E402

CONF = {label: (fn, size) for label, fn, size in CONFIGS}


def scale_arg():
    return sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"


def build(docs, label):
    fn, size = CONF[label]
    chunks = [c for d in docs for c in fn(d, size)]
    return chunks


def questions():
    return [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
            if qa.get("evidence") and qa.get("qtype") != "unanswerable"]


def ranks(scale, label, qs):
    """{qa_id: 根拠が最初に出た順位(上位10件に無ければ None)}。chunk_compare.py と同じ数え方。"""
    index = VectorIndex(build(docs_for(scale), label), Embedder(), tag=f"l05-{scale}-{label}-build")
    out = {}
    for qa in qs:
        hits = index.search(qa["question"], k=10, tag=f"l05-{scale}-{label}-ask")
        out[qa["qa_id"]] = first_hit(qa["evidence"], [norm(index.by_id(cid)["text"]) for cid, _ in hits])
    return out


def cmd_chunks(doc_id, label="見出し800字"):
    doc = next(d for d in docs_for("S") if d["doc_id"] == doc_id)
    for c in build([doc], label):
        first = c["text"].split("\n")
        head = first[0] if not first[0].startswith("[") else first[0] + " " + (first[1] if len(first) > 1 else "")
        print(f"{c['id']:<8} {len(c['text']):>4}字  {head[:60]}")


def cmd_rank(qid):
    scale = scale_arg()
    qa = next(q for q in questions() if q["qa_id"] == qid)
    print(f"{qid} [{qa['qtype']}] {qa['question']}")
    for ev in qa["evidence"]:
        print(f"  根拠 {ev['doc_id']}「{ev['quote'][:40]}」")
    for label, _, _ in CONFIGS:
        r = ranks(scale, label, [qa])[qid]
        print(f"  {label}: {f'{r}位' if r else '上位10件に無い'}")


def cmd_moved(a, b):
    scale, qs = scale_arg(), questions()
    ra, rb = ranks(scale, a, qs), ranks(scale, b, qs)
    hit = lambda r: r is not None and r <= 5  # noqa: E731
    up = [q for q in qs if not hit(ra[q["qa_id"]]) and hit(rb[q["qa_id"]])]
    down = [q for q in qs if hit(ra[q["qa_id"]]) and not hit(rb[q["qa_id"]])]
    print(f"{a} → {b}(規模{scale}、{len(qs)}問)")
    print(f"上位5件に入った: {len(up)}問 / 落ちた: {len(down)}問")
    for name, lst in (("入った", up), ("落ちた", down)):
        for q in lst[:8]:
            print(f"  {name} {q['qa_id']} {ra[q['qa_id']] or '圏外'}→{rb[q['qa_id']] or '圏外'} {q['question'][:36]}")


def cmd_by(kind):
    scale, qs = scale_arg(), questions()
    groups = defaultdict(list)
    for q in qs:
        keys = [q["qtype"]] if kind == "型" else (q.get("dirt") or ["(タグなし)"])
        for k in keys:
            groups[k].append(q["qa_id"])
    labels = [label for label, _, _ in CONFIGS]
    res = {label: ranks(scale, label, qs) for label in labels}
    print(f"| {kind} | 問数 | " + " | ".join(labels) + " |")
    print("|---|---:|" + "---:|" * len(labels))
    for k, ids in sorted(groups.items(), key=lambda x: -len(x[1])):
        cells = [f"{sum(1 for i in ids if res[l][i] and res[l][i] <= 5) / len(ids):.2f}" for l in labels]
        print(f"| {k} | {len(ids)} | " + " | ".join(cells) + " |")
    allc = [f"{sum(1 for v in res[l].values() if v and v <= 5) / len(qs):.3f}" for l in labels]
    print(f"| 全体 | {len(qs)} | " + " | ".join(allc) + " |")


def main():
    args = [a for i, a in enumerate(sys.argv[1:], 1) if a != "--scale" and sys.argv[i - 1] != "--scale"]
    cmd, rest = args[0], args[1:]
    {"chunks": cmd_chunks, "rank": cmd_rank, "moved": cmd_moved, "by": cmd_by}[cmd](*rest)


if __name__ == "__main__":
    main()
