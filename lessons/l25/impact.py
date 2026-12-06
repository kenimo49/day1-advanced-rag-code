"""コードのグラフに質問する(講25)。「チャンク分割を変えるとどこに響くか」を、l24で作ったグラフで
引く。`impacted_by()` は対象の関数を(直接・間接に)呼んでいる関数を全部返すので、変更の影響範囲が
手で`grep`するより漏れなく分かる。

使い方: python3 lessons/l25/impact.py [関数名(例: course.chunk.struct)]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.codegraph import build, impacted_by  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "l24"))
from build import target_files  # noqa: E402

DEFAULT_TARGETS = ["course.chunk.struct", "course.answer.answer", "course.llm.chat"]


def main():
    g = build(ROOT, target_files())
    targets = sys.argv[1:] or DEFAULT_TARGETS
    for target in targets:
        if target not in g:
            print(f"{target}: グラフに無い(名前を確かめる)")
            continue
        affected = impacted_by(g, target)
        by_file = {}
        for a in affected:
            by_file.setdefault(g.nodes[a].get("file", "?"), []).append(a)
        print(f"\n{target} を変えると響く関数: {len(affected)}件")
        for f, names in sorted(by_file.items()):
            print(f"  {f}: {', '.join(sorted(n.rsplit('.', 1)[-1] for n in names))}")


if __name__ == "__main__":
    main()
