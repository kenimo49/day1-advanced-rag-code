"""別名の表で名寄せする(講13)。正解の関係表が持つ別名(例: 精算くん → 経費精算システム)を
`course/kg.alias_table()` で表にし、l11の抜き出し結果に適用する前後で講12の採点を比べる。

使い方: python3 lessons/l13/resolve.py [--all] [--strict]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import kg  # noqa: E402
from course.graph import gold_triples, load_graph  # noqa: E402
from course.loader import load_docs  # noqa: E402


def build_pred(extracted, doc_names_table, alias):
    pred = set()
    for doc_id, triples in extracted.items():
        for t in triples:
            pred.add((
                kg.key(t["subject"], t["subject_type"], doc_id, doc_names_table, alias),
                t["relation"],
                kg.key(t["object"], t["object_type"], doc_id, doc_names_table, alias),
            ))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    scope, names = ("all" if args.all else "sample10"), ("strict" if args.strict else "free")
    path = ROOT / "cache" / "kg" / f"extract-{scope}-{names}.json"
    if not path.exists():
        sys.exit(f"{path} が無い。先に lessons/l11/extract.py を実行する")
    extracted = json.load(open(path))

    nodes, edges, _ = load_graph()
    gold = gold_triples(nodes, edges)
    alias = kg.alias_table(nodes)
    doc_names_table = kg.doc_names(load_docs(ROOT / "data" / "files" / "clean"))

    print("別名の表の例(精算・システム系):")
    for k, v in sorted(alias.items()):
        if k != v and ("精算" in v or "システム" in v):
            print(f"  {k} → {v}")

    before = kg.score(build_pred(extracted, doc_names_table, None), gold)
    after = kg.score(build_pred(extracted, doc_names_table, alias), gold)
    print(f"\n名寄せ前: precision {before['precision']} recall {before['recall']} f1 {before['f1']}")
    print(f"名寄せ後: precision {after['precision']} recall {after['recall']} f1 {after['f1']}")
    print(f"再現率の変化: {(after['recall'] - before['recall']) * 100:+.1f}pt")


if __name__ == "__main__":
    main()
