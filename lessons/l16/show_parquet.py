"""講16: GraphRAG(本家)が書き出した parquet を表で見る。API は呼ばない。

使い方: python3 lessons/l16/show_parquet.py [counts|levels|types|names]   (省略すると全部)
  counts  ファイルごとの行数
  levels  まとまり(communities)の階層ごとの数と、一番上の階層の題
  types   抜き出された名前(entities)の種類ごとの数
  names   「精算くん」「EX」「経費精算システム」の3行と、経費精算システムと精算くんの間の線の説明
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DIR = ROOT / "cache" / "graphrag"
NAMES = ["経費精算システム", "精算くん", "EX"]

pd.set_option("display.max_colwidth", 120)
pd.set_option("display.width", 200)


def read(name):
    return pd.read_parquet(DIR / f"{name}.parquet")


def counts():
    for name in ["entities", "relationships", "communities", "community_reports"]:
        print(f"{name}: {len(read(name))}行")


def levels():
    com = read("communities")
    print("階層ごとのまとまりの数")
    print(com["level"].value_counts().sort_index().to_string())
    rep = read("community_reports")
    print("\n一番上の階層 (level 0) の題")
    for t in rep[rep["level"] == 0]["title"]:
        print(f"  {t}")


def types():
    ent = read("entities")
    print("名前の種類ごとの数 (空欄は種類が付かなかったもの)")
    print(ent["type"].replace("", "(空欄)").value_counts().to_string())


def names():
    ent = read("entities")
    for r in ent[ent["title"].isin(NAMES)].itertuples():
        print(f"[{r.title}] 種類 {r.type}\n  {r.description}")
    rel = read("relationships")
    pair = rel[rel["source"].isin(NAMES[:2]) & rel["target"].isin(NAMES[:2])]
    print("\n経費精算システムと精算くんの間の線")
    for r in pair.itertuples():
        print(f"[{r.source} - {r.target}]\n  {r.description}")


def main():
    if not DIR.exists():
        sys.exit(f"{DIR} がありません。配布の day1-cache.zip を展開してください (docs/setup-guide.md の 6)")
    which = sys.argv[1:] or ["counts", "levels", "types", "names"]
    for i, w in enumerate(which):
        if i:
            print()
        print(f"== {w} ==")
        {"counts": counts, "levels": levels, "types": types, "names": names}[w]()


if __name__ == "__main__":
    main()
