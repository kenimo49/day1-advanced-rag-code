"""diagnose.py の中身を1問ずつ見る(講04)。

diagnose.py と同じ検索・回答・採点をもう一度たどり(キャッシュから返るので費用は0)、
間違えた問を「止まった場所」つきで一覧にする。1問を指定すると、根拠の順位と答えまで出す。

使い方:
  python3 lessons/l04/cases.py [--scale S|L]                     間違えた問の一覧
  python3 lessons/l04/cases.py --scale L --stage embedding       止まった場所で絞る
  python3 lessons/l04/cases.py --scale L --dirt RENAME           汚れのタグで絞る
  python3 lessons/l04/cases.py --scale L --stale                 古い版の値で答えた問だけ
  python3 lessons/l04/cases.py --scale L --qid Q1007             1問をくわしく
  python3 lessons/l04/cases.py --scale L --types                 質問の型ごとの正答率
(先に ingest.py と diagnose.py を同じ規模で回しておく)
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.answer import answer
from course.diagnose import locate
from course.loader import load_questions
from course.score import norm, score_answer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import INDEX_PATHS, docs_for  # noqa: E402


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def evidence_rank(evidence, chunks_by_id, ranked_ids):
    """根拠ごとに、上位30件の何位に根拠を含むチャンクが来たか(来なければ None)。"""
    out = []
    for ev in evidence:
        e = norm(ev["quote"])
        pos = next((i + 1 for i, cid in enumerate(ranked_ids)
                    if chunks_by_id[cid]["doc"] == ev["doc_id"] and e in norm(chunks_by_id[cid]["text"])), None)
        out.append((ev["doc_id"], ev["quote"], pos))
    return out


def main():
    scale = arg("--scale", "L")
    qid, want_stage, want_dirt = arg("--qid"), arg("--stage"), arg("--dirt")
    with open(INDEX_PATHS[scale], "rb") as f:
        index = pickle.load(f)
    chunks_by_id = {c["id"]: c for c in index.chunks}
    doc_texts = {d["doc_id"]: d["text"] for d in docs_for(scale)}
    questions = load_questions(ROOT / "data" / "queries", split="test")
    if qid:
        questions = [qa for qa in questions if qa["qa_id"] == qid]

    rows, by_type = [], {}
    for qa in questions:
        hits30 = index.search(qa["question"], k=30, tag="l04-diag")
        ranked_ids = [cid for cid, _ in hits30]
        chunks = [chunks_by_id[cid] for cid in ranked_ids[:5]]
        out = answer(qa["question"], chunks, tag="l04-diag", asker_profile=qa.get("asker_profile"), as_of=qa.get("as_of"))
        s = score_answer(qa, out["answer"])
        n_ok = by_type.setdefault(qa["qtype"], [0, 0])
        n_ok[0] += s["correct"]
        n_ok[1] += 1
        stage = "ok"
        if not s["correct"]:
            stage = (locate(qa["evidence"], doc_texts, chunks_by_id, ranked_ids, out["context_ids"], s["correct"], k=5)
                     if qa.get("evidence") else "(根拠なし)")
        if qid:
            print(f"{qa['qa_id']}  型: {qa['qtype']}  汚れ: {', '.join(qa.get('dirt') or []) or '(なし)'}")
            print(f"質問: {qa['question']}")
            print(f"質問者: {qa.get('asker_profile')}  基準日: {qa.get('as_of')}")
            print(f"正解の語: {qa['answer'].get('keys')}  古い値: {qa['answer'].get('stale')}")
            for doc_id, quote, pos in evidence_rank(qa.get("evidence") or [], chunks_by_id, ranked_ids):
                where = f"上位30件の {pos}位" if pos else "上位30件に無い"
                print(f"根拠 {doc_id}「{quote[:30]}」: {where}")
            print(f"上位5件: {', '.join(ranked_ids[:5])}")
            print(f"答え: {out['answer']}")
            print(f"判定: {'正解' if s['correct'] else '不正解'}  古い版の値: {bool(s.get('stale'))}  止まった場所: {stage}")
            return
        if stage == "ok":
            continue
        if want_stage and stage != want_stage:
            continue
        if want_dirt and want_dirt not in (qa.get("dirt") or []):
            continue
        if "--stale" in sys.argv and not s.get("stale"):
            continue
        rows.append((qa["qa_id"], stage, "古" if s.get("stale") else "", ",".join(qa.get("dirt") or []), qa["question"]))

    if "--types" in sys.argv:
        for t, (k, n) in sorted(by_type.items(), key=lambda x: -x[1][1]):
            print(f"  {t}: {k}/{n} ({k / n:.1%})")
        return
    for r in rows:
        print(f"{r[0]}  {r[1]:<10} {r[2]:<2} {r[3]:<12} {r[4][:40]}")
    print(f"\n{len(rows)}問")


if __name__ == "__main__":
    main()
