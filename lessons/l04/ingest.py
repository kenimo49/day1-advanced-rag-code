"""見本10本から全部(規模L、224本)へ(講04)。

4形式の取り込み(course/loader.py)と素朴な RAG と同じ fixed500 チャンクで索引を作る。

使い方: python3 lessons/l04/ingest.py [--scale S|L]   (既定は L。S は汚れありの74本で、講03までとの比べ用)
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import chunks_for
from course.loader import load_docs
from course.search import Embedder, VectorIndex

INDEX_PATHS = {"L": ROOT / "cache" / "l04_index_l.pkl", "S": ROOT / "cache" / "l04_index_s.pkl"}


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def main():
    scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
    docs = docs_for(scale)
    print(f"読み込んだ文書(規模{scale}): {len(docs)}件")
    chunks = chunks_for(docs, "fixed500")
    print(f"チャンク: {len(chunks)}件(500字区切り)")
    index = VectorIndex(chunks, Embedder(), tag="l04-build")
    path = INDEX_PATHS[scale]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(index, f)
    print(f"索引を保存: {path}")


if __name__ == "__main__":
    main()
