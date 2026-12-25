"""埋め込みモデルを比べる(講06)。見出し800字チャンクで、small・large・ruri-v3-310m(ローカル)を比べる。

評判でなく自分の評価セットで選ぶ。ruri-v3-310m は CPU だと計算が重い(規模Lで数分。iris-pc の CPU・transformers 4系で約6分)。
`pip install sentence-transformers` と動く huggingface-hub の版が要るので、別の venv で
`cache/` に計算済みの埋め込みを作っておき、収録ではそれを読む運用にしてよい。

注意(2026-12-07確認): ローカルモデルの結果は sentence-transformers・huggingface-hub の
バージョンに左右される。同じ手順でも時期によって数値が変わりうるので、「評判でなく自分の
評価セットで選ぶ」という結論の実例として、手元で測り直した数字を使うこと(README記載の値を
鵜呑みにしない)。

使い方: python3 lessons/l06/compare_embed.py [--scale S|L|both] [--models small,large,ruri]
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.chunk import struct
from course.loader import load_docs, load_questions
from course.score import norm
from course.search import Embedder, VectorIndex

MODELS = {"small": "text-embedding-3-small", "large": "text-embedding-3-large", "ruri": "ruri-v3-310m"}


def docs_for(scale):
    docs = load_docs(ROOT / "data" / "files" / "dirty")
    if scale == "L":
        docs += load_docs(ROOT / "data" / "files" / "dirty_add")
    return docs


def first_hit(evidence, chunk_texts_norm):
    quotes = [norm(e["quote"]) for e in evidence]
    for i, t in enumerate(chunk_texts_norm):
        if any(q in t for q in quotes):
            return i + 1
    return None


def measure(docs, model, questions, k=10, tag="l06"):
    chunks = []
    for d in docs:
        chunks += struct(d, 800)
    index = VectorIndex(chunks, Embedder(model), tag=f"{tag}-build")

    def rank(qa):
        hits = index.search(qa["question"], k=k, tag=f"{tag}-ask")
        return [norm(index.by_id(cid)["text"]) for cid, _ in hits]

    # ローカルモデルはスレッド分けしない(CPU計算なので並列化の意味が薄い)
    if model in Embedder.LOCAL:
        ranked = [rank(qa) for qa in questions]
    else:
        with ThreadPoolExecutor(8) as ex:
            ranked = list(ex.map(rank, questions))
    firsts = [first_hit(qa["evidence"], texts) for qa, texts in zip(questions, ranked)]
    n = len(firsts)
    return {"chunks": len(chunks),
            "hit1": sum(1 for f in firsts if f == 1) / n,
            "hit5": sum(1 for f in firsts if f and f <= 5) / n}


def main():
    scale_arg = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "both"
    scales = ["S", "L"] if scale_arg == "both" else [scale_arg]
    model_arg = sys.argv[sys.argv.index("--models") + 1] if "--models" in sys.argv else "small,large,ruri"
    names = model_arg.split(",")

    print("| モデル | " + " | ".join(f"{s} 上位1件 | {s} 上位5件" for s in scales) + " |", file=sys.stderr)
    rows = {}
    for scale in scales:
        docs = docs_for(scale)
        questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test")
                     if qa.get("evidence") and qa.get("qtype") != "unanswerable"]
        print(f"# 規模{scale}: 文書{len(docs)}件、根拠のある質問{len(questions)}件", file=sys.stderr)
        for name in names:
            r = measure(docs, MODELS[name], questions, tag=f"l06-{scale}-{name}")
            rows[(scale, name)] = r
            print(f"  {name}: chunks={r['chunks']} hit1={r['hit1']:.3f} hit5={r['hit5']:.3f}", file=sys.stderr)

    for name in names:
        row = [name]
        for scale in scales:
            r = rows[(scale, name)]
            row += [f"{r['hit1']:.3f}", f"{r['hit5']:.3f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
