"""LLMで関係を抜き出す(講11)。既定は見本の10本(D01〜D10)。`--all` で規模Sの全74本に広げ、
名前の付け方(free/strict)ごとの抜き出し数と費用を見積もる。

使い方: python3 lessons/l11/extract.py [--all] [--strict]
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
    args = ap.parse_args()

    docs = load_docs(ROOT / "data" / "files" / "clean")
    if not args.all:
        docs = [d for d in docs if d["doc_id"] in SAMPLE_10]
    tag = f"l11-extract-{'strict' if args.strict else 'free'}"

    usd0, _ = llm.total_cost()
    with ThreadPoolExecutor(8) as ex:
        triples = list(ex.map(lambda d: kg.extract(d, strict_names=args.strict, tag=tag), docs))
    usd = llm.total_cost()[0] - usd0

    n_triples = sum(len(t) for t in triples)
    print(f"文書 {len(docs)} 本、抜き出した関係 {n_triples} 件、費用 ${usd:.3f}")
    if not args.all:
        print(f"全74本に広げた見積もり: 約 ${usd / len(docs) * 74:.2f}")

    out_dir = ROOT / "cache" / "kg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"extract-{'all' if args.all else 'sample10'}-{'strict' if args.strict else 'free'}.json"
    json.dump({d["doc_id"]: t for d, t in zip(docs, triples)}, open(out_path, "w"), ensure_ascii=False, indent=1)
    print("保存先:", out_path)


if __name__ == "__main__":
    main()
