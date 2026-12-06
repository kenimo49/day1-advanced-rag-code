"""作ったグラフの正しさを測る(講12)。l11で抜き出した結果(cache/kg/extract-*.json)を、正解の関係表
(data/graph/)と照らして適合率・再現率・関係の種類ごとの内訳を出す。

名寄せ無しだと、別表記のまま比べるので低く出る。`--alias` を付けると `course/kg.alias_table()`
(正解側の別名の表)で名寄せしてから比べる(講13)。

使い方: python3 lessons/l12/score_kg.py [--all] [--strict] [--alias]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="l11 --all で作った全74本の抜き出し結果を使う")
    ap.add_argument("--strict", action="store_true", help="l11 --strict で作った抜き出し結果を使う")
    ap.add_argument("--alias", action="store_true", help="正解側の別名の表で名寄せしてから比べる")
    args = ap.parse_args()

    scope = "all" if args.all else "sample10"
    names = "strict" if args.strict else "free"
    path = ROOT / "cache" / "kg" / f"extract-{scope}-{names}.json"
    if not path.exists():
        sys.exit(f"{path} が無い。先に lessons/l11/extract.py を実行する"
                 + (" (--all --strict も)" if args.all or args.strict else ""))
    extracted = json.load(open(path))

    docs = load_docs(ROOT / "data" / "files" / "clean")
    doc_names_table = kg.doc_names(docs)
    nodes, edges, _ = load_graph()
    gold = gold_triples(nodes, edges)
    alias = kg.alias_table(nodes) if args.alias else None

    pred = set()
    for doc_id, triples in extracted.items():
        for t in triples:
            pred.add((
                kg.key(t["subject"], t["subject_type"], doc_id, doc_names_table, alias),
                t["relation"],
                kg.key(t["object"], t["object_type"], doc_id, doc_names_table, alias),
            ))

    result = kg.score(pred, gold)
    print(f"names={names} alias={args.alias}: pred {result['pred']} gold {result['gold']} tp {result['tp']} "
          f"precision {result['precision']} recall {result['recall']} f1 {result['f1']}")
    for rel, s in sorted(result["by_relation"].items()):
        print(f"  {rel}: gold {s['gold']} pred {s['pred']} tp {s['tp']} "
              f"precision {s['precision']} recall {s['recall']}")


if __name__ == "__main__":
    main()
