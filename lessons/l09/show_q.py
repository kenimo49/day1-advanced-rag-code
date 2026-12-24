"""講09 の結果を1問ずつ見る。report.py と同じ素朴/改善後(hybrid+書き換え+rerank)を、指定した問だけ流し、
正解の語のどれが答えに入ったか・上位5件がどの文書だったかを出す。

report.py を一度回したあとならキャッシュから返る(API も rerank の計算も増えない)。

使い方:
  python3 lessons/l09/show_q.py Q1035 Q1047            # 規模S・汚れあり版
  python3 lessons/l09/show_q.py --variant clean Q1047  # 汚れなし版
  python3 lessons/l09/show_q.py --list enumerate       # その型(または汚れ)の問の一覧と、改善後の正誤
  python3 lessons/l09/show_q.py --spread enumerate     # 根拠が何文書に散らばっているか別に、改善後の正解と
                                                       # 根拠の文書が上位5件に入った割合
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l08"))

from course.answer import answer  # noqa: E402
from course.chunk import fixed, struct  # noqa: E402
from course.loader import load_questions  # noqa: E402
from course.score import has, norm, score_answer  # noqa: E402
from course.search import BM25Index, Embedder, Reranker, VectorIndex, rrf  # noqa: E402
from report import LARGE, SMALL, docs_for  # noqa: E402
from rewrite import rewrite2  # noqa: E402


def build(docs, variant, scale):
    tag = f"l09-{variant}{scale}"
    naive_chunks = [c for d in docs for c in fixed(d, 500)]
    naive = VectorIndex(naive_chunks, Embedder(SMALL), tag=f"{tag}-naive-build")
    chunks = [c for d in docs for c in struct(d, 800)]
    better = VectorIndex(chunks, Embedder(LARGE), tag=f"{tag}-better-build")
    return tag, naive, better, BM25Index(chunks), {c["id"]: c["text"] for c in chunks}


def run_one(qa, tag, naive, better, bm25, texts, reranker):
    hits = naive.search(qa["question"], k=5, tag=f"{tag}-naive-ask")
    n_chunks = [naive.by_id(c) for c, _ in hits]
    n_out = answer(qa["question"], n_chunks, tag=f"{tag}-naive-answer",
                   asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
    q = rewrite2(qa["question"])
    ids = [c for c, _ in rrf(better.search(q, k=20, tag=f"{tag}-better-ask"), bm25.search(q, k=20), top=20)]
    ids = [c for c, _ in reranker.rerank(qa["question"], [(c, 0) for c in ids], texts, top=5)]
    b_chunks = [better.by_id(c) for c in ids]
    b_out = answer(qa["question"], b_chunks, tag=f"{tag}-better-answer",
                   asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
    return (n_chunks, n_out["answer"]), (b_chunks, b_out["answer"]), q


def show(qa, res):
    (n_chunks, n_ans), (b_chunks, b_ans), q = res
    print(f"=== {qa['qa_id']}  型={qa['qtype']}  汚れ={','.join(qa.get('dirt') or []) or 'なし'}")
    print(f"質問: {qa['question']}")
    print(f"書き換え: {q}")
    keys = qa["answer"].get("keys")
    print(f"正解: {qa['answer']['text']}")
    ev = sorted({e['doc_id'] for e in qa.get('evidence', [])})
    print(f"根拠の文書: {' '.join(ev) or '(なし)'}")
    for name, chunks, ans in (("素朴", n_chunks, n_ans), ("改善後", b_chunks, b_ans)):
        s = score_answer(qa, ans)
        print(f"--- {name}: {'正解' if s['correct'] else '不正解'}")
        print(f"  上位5件の文書: {' '.join(c['doc'] for c in chunks)}")
        if keys:
            a = norm(ans)
            marks = ["○" if has(a, alts) else "×" for alts in keys]
            print("  正解の語: " + "  ".join(f"{m}{alts[0]}" for m, alts in zip(marks, keys)))
        print("  答え: " + ans.replace("\n", " ")[:300])
    print()


def main():
    args = sys.argv[1:]
    scale = args[args.index("--scale") + 1] if "--scale" in args else "S"
    variant = args[args.index("--variant") + 1] if "--variant" in args else "dirty"
    listing = args[args.index("--list") + 1] if "--list" in args else None
    spread = args[args.index("--spread") + 1] if "--spread" in args else None
    ids = [a for a in args if a.startswith("Q")]

    questions = load_questions(ROOT / "data" / "queries", split="test")
    built = build(docs_for(variant, scale), variant, scale)
    reranker = Reranker()

    if listing:
        picked = [qa for qa in questions if qa["qtype"] == listing or listing in (qa.get("dirt") or [])]
        ok = 0
        for qa in picked:
            (_, n_ans), (_, b_ans), _ = run_one(qa, *built, reranker)
            sn, sb = score_answer(qa, n_ans), score_answer(qa, b_ans)
            ok += sb["correct"]
            kr = f" 語{sb['key_recall']:.0%}" if "key_recall" in sb else ""
            print(f"{qa['qa_id']}  素朴{'○' if sn['correct'] else '×'} 改善後{'○' if sb['correct'] else '×'}{kr}  {qa['question'][:50]}")
        print(f"\n改善後の正解 {ok}/{len(picked)}")
    if spread:
        rows = {}
        for qa in questions:
            if qa["qtype"] != spread and spread not in (qa.get("dirt") or []):
                continue
            ev = {e["doc_id"] for e in qa.get("evidence", [])}
            if not ev:
                continue
            _, (b_chunks, b_ans), _ = run_one(qa, *built, reranker)
            band = "1文書" if len(ev) == 1 else "2文書" if len(ev) == 2 else "3文書以上"
            r = rows.setdefault(band, [0, 0, 0.0])
            r[0] += score_answer(qa, b_ans)["correct"]
            r[1] += 1
            r[2] += len(ev & {c["doc"] for c in b_chunks}) / len(ev)
        print(f"| 根拠の文書の数 | 問 | 改善後の正解 | 根拠の文書が上位5件に入った割合 |")
        for band in ("1文書", "2文書", "3文書以上"):
            if band in rows:
                ok, n, cov = rows[band]
                print(f"| {band} | {n} | {ok}/{n} ({ok / n:.0%}) | {cov / n:.0%} |")
    for qa in questions:
        if qa["qa_id"] in ids:
            show(qa, run_one(qa, *built, reranker))
    if reranker.scored:
        print(f"(rerank を新しく {reranker.scored} 組計算した)", file=sys.stderr)


if __name__ == "__main__":
    main()
