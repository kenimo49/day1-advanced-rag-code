"""LLMで関係を抜き出す(講11)。既定は見本の10本(D01〜D10)。`--all` で規模Sの全74本に広げ、
名前の付け方(free/strict)ごとの抜き出し数と費用を見積もる。

`--doc D02` で1本だけ抜き出し、件数と最初の数件を表示する(まず1つの文書で、指示の書き間違いが無いかを見る)。
結果は cache/kg/ に保存しない(講12の採点に使う結果を上書きしないため)。

使い方: python3 lessons/l11/extract.py [--all] [--strict] [--doc D02 [--show 5]]
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import kg, llm  # noqa: E402
from course.loader import load_docs  # noqa: E402

SAMPLE_10 = [f"D{i:02d}" for i in range(1, 11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="規模S全体(74本)で抜き出す")
    ap.add_argument("--strict", action="store_true", help="名前の付け方を正式名に限定する")
    ap.add_argument("--doc", help="この1本だけ抜き出して表示する(例: D02)")
    ap.add_argument("--show", type=int, default=5, help="--doc のとき表示する件数")
    args = ap.parse_args()

    docs = load_docs(ROOT / "data" / "files" / "clean")
    if args.doc:
        doc = next((d for d in docs if d["doc_id"] == args.doc), None)
        if doc is None:
            sys.exit(f"{args.doc} が無い")
        tag = f"l11-extract-{'strict' if args.strict else 'free'}"
        mark = llm.cost_mark()
        triples = kg.extract(doc, strict_names=args.strict, tag=tag)
        print(f"{doc['doc_id']} {doc['title']}: 抜き出した関係 {len(triples)} 件")
        for t in triples[: args.show]:
            print(f"  {t['subject']} ({t['subject_type']}) -[{t['relation']}]-> {t['object']} ({t['object_type']})")
            print(f"    根拠: {t['evidence'][:80]}")
        print(llm.cost_line(mark))
        return
    if not args.all:
        docs = [d for d in docs if d["doc_id"] in SAMPLE_10]
    tag = f"l11-extract-{'strict' if args.strict else 'free'}"

    mark = llm.cost_mark()
    with ThreadPoolExecutor(8) as ex:
        triples = list(ex.map(lambda d: kg.extract(d, strict_names=args.strict, tag=tag), docs))
    usd = llm.total_cost()[0] - mark[0]
    usd_nc = llm.total_cost(if_uncached=True)[0] - mark[1]

    n_triples = sum(len(t) for t in triples)
    print(f"文書 {len(docs)} 本、抜き出した関係 {n_triples} 件、費用 ${usd:.3f}(キャッシュが無かったら ${usd_nc:.3f})")
    if not args.all:
        print(f"全74本に広げた見積もり: 約 ${usd_nc / len(docs) * 74:.2f}(キャッシュが無かったときの費用から)")

    out_dir = ROOT / "cache" / "kg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"extract-{'all' if args.all else 'sample10'}-{'strict' if args.strict else 'free'}.json"
    json.dump({d["doc_id"]: t for d, t in zip(docs, triples)}, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("保存先:", out_path)


if __name__ == "__main__":
    main()
