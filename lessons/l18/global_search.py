"""グローバル検索(講18): 正解の関係表をまとまり(コミュニティ)に分け、各まとまりを要約してから、
map-reduceで全体を問う質問に答える。「まるごと渡す」(full_context.py)が入らない規模になったときの
代わりの手段。

使い方: python3 lessons/l18/global_search.py [--question "..."]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import graphrag, llm  # noqa: E402
from course.graph import gold_as_graphrag_triples, load_graph  # noqa: E402

DEFAULT_QUESTIONS = [
    "出張に関わる承認の流れは、部署と役職でどう変わるか",
    "社内システムにはどんなものがあり、それぞれどの手続きで使われているか",
    "部署名の改称や規程の改定など、時間とともに変わったものにはどんなものがあるか",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--question", action="append", default=None)
    args = ap.parse_args()
    questions = args.question or DEFAULT_QUESTIONS

    nodes, edges, _ = load_graph()
    g = graphrag.build_graph(gold_as_graphrag_triples(nodes, edges))
    comms = graphrag.communities(g)
    print(f"ノード {g.number_of_nodes()} 件・まとまり {len(comms)} 個(最小3件)")

    usd0, _ = llm.total_cost()
    summaries = [graphrag.summarize_community(c, g, tag="l18-community") for c in comms]
    for i, (c, s) in enumerate(zip(comms, summaries)):
        print(f"  まとまり{i} ({len(c)}件): {s.splitlines()[0][:60]}")

    for q in questions:
        text, n_used = graphrag.global_search(q, summaries, tag="l18-global")
        print(f"\n質問: {q}")
        print(f"関係ありと判定されたまとまり: {n_used}/{len(comms)}")
        print(f"回答: {text[:300]}")

    print(f"\n費用 ${llm.total_cost()[0] - usd0:.3f}")


if __name__ == "__main__":
    main()
