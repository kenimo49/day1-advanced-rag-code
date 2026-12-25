"""抜き取り検査(講12): 「正解の関係表に無い」と出た関係から無作為に20件を抜き、根拠の文と並べて表示する。
1件ずつ根拠の文と照らして、本当の誤りか、正しいのに正解に無いだけかを人が判定する(API は使わない)。

既定は docs/kg-audit-sample20.md と同じ条件(全74本・名前の付け方 strict・名寄せあり・乱数シード42)で、
同じ20件が出る。`--no-alias` で名寄せ前の結果から抜く(講12 を名寄せ前の値で話すとき)。

使い方: python3 lessons/l12/audit_sample.py [--no-alias] [--free] [--seed 42] [--n 20]
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import kg  # noqa: E402
from course.graph import gold_triples, load_graph  # noqa: E402
from course.loader import load_docs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-alias", action="store_true", help="名寄せせずに照らした結果から抜く")
    ap.add_argument("--free", action="store_true", help="名前の指示なし(l11 --all)の結果から抜く")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    names = "free" if args.free else "strict"
    path = ROOT / "cache" / "kg" / f"extract-all-{names}.json"
    if not path.exists():
        sys.exit(f"{path} が無い。先に lessons/l11/extract.py --all" + ("" if args.free else " --strict") + " を実行する")
    extracted = json.load(open(path))

    docs = load_docs(ROOT / "data" / "files" / "clean")
    nodes, edges, _ = load_graph()
    gold = gold_triples(nodes, edges)
    alias = None if args.no_alias else kg.alias_table(nodes)
    pred = kg.pred_keys(extracted, kg.doc_names(docs), alias)

    miss = sorted(k for k in pred if k not in gold)
    sample = random.Random(args.seed).sample(miss, min(args.n, len(miss)))
    print(f"names={names} alias={not args.no_alias}: 抜き出した {len(pred)}件のうち、正解の関係表に無い {len(miss)}件から"
          f" {len(sample)}件(シード{args.seed})")
    for i, k in enumerate(sample, 1):
        doc_id, t = pred[k]
        print(f"\n{i:2d}. [{doc_id}] {t['subject']} -[{t['relation']}]-> {t['object']}")
        print(f"    根拠: {t['evidence'][:160]}")
    print("\n判定のしかた: 根拠の文がその関係を言っていれば「正しいが正解に無い」、言っていなければ「誤り」")


if __name__ == "__main__":
    main()
