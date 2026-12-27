"""講10: 正解の関係表(data/graph/*.parquet)の関係を、ノードの番号でなく名前で見る。API は呼ばない。

使い方: python3 lessons/l10/show_edges.py [関係の種類]   (既定は RENAMED_TO = 改称)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
GRAPH = ROOT / "data" / "graph"


def main():
    rel = sys.argv[1] if len(sys.argv) > 1 else "RENAMED_TO"
    nodes = pd.read_parquet(GRAPH / "nodes.parquet").set_index("node_id")["name"]
    e = pd.read_parquet(GRAPH / "edges.parquet")
    e = e[e["rel"] == rel].copy()
    e["元"] = e["src"].map(nodes).fillna(e["src"])
    e["先"] = e["dst"].map(nodes).fillna(e["dst"])
    print(f"{rel}: {len(e)}件")
    print(e[["元", "rel", "先", "doc_id", "valid_from", "valid_to"]].to_string(index=False))


if __name__ == "__main__":
    main()
