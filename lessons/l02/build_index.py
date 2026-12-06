"""見本10本(D01〜D10)を読み込み、500字で切って、埋め込みの索引を作る。

使い方: python3 lessons/l02/build_index.py
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import chunks_for
from course.loader import load_docs
from course.search import Embedder, VectorIndex

SAMPLE_10 = {f"D{i:02d}" for i in range(1, 11)}
INDEX_PATH = ROOT / "cache" / "l02_index.pkl"


def main():
    docs = load_docs(ROOT / "data" / "files" / "dirty", doc_ids=SAMPLE_10)
    print(f"読み込んだ文書: {len(docs)}件")
    chunks = chunks_for(docs, "fixed500")
    print(f"チャンク: {len(chunks)}件(500字区切り)")
    index = VectorIndex(chunks, Embedder(), tag="l02-build")
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(index, f)
    print(f"索引を保存: {INDEX_PATH}")


if __name__ == "__main__":
    main()
