"""文書の改定に合わせて、変わったところだけ入れ直す(講22)。実際の改定ではなく、改定を模した
変更を2本の文書(旅費規程D02・社内FAQ D06)に加えた「次の版」を作って試す。

- チャンクの本文のハッシュで差分を取り、変わった・増えたチャンクだけを数える(全部埋め直す必要が無い)
- 古い索引のまま答えた場合 vs 差分だけ入れ直した索引で答えた場合を、変更箇所についての質問で比べる
- グラフ: 変わった文書だけ関係を抜き出し直し、全部抜き出し直す場合との呼び出し回数を比べる

使い方: python3 lessons/l22/update.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import kg, llm  # noqa: E402
from course.answer import answer  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs  # noqa: E402
from course.score import score_answer  # noqa: E402
from course.search import Embedder, VectorIndex  # noqa: E402

EDITS = [
    ("D02", "出張終了日から14日以内", "出張終了日から10日以内"),
    ("D02", "4級 | 2,200円 | 10,500円 | 9,000円", "4級 | 2,400円 | 10,500円 | 9,000円"),
    ("D02", "第3章　海外出張",
     "（オンライン会議の優先）\n第8条の2　社内の打合せを目的とする出張は、申請の前に、"
     "オンライン会議で代えられないかを所属長と確認しなければならない。\n第3章　海外出張"),
    ("D06", "支払証明書（様式あり）で代えられる場合があります。",
     "支払証明書（様式あり）で代えられる場合があります。支払証明書は、紛失に気づいた日から7日以内に提出してください。"),
    ("D06", "Q. 福岡に出張するときの宿泊料の上限は？\nA. 旅費規程の別表をご確認ください。（2025年4月更新）\n", ""),
]
QS = [
    ("出張の旅費の精算は、出張が終わってから何日以内に申請すればいい?", [["10日以内", "10日"]]),
    ("職位区分4級の国内出張の日当はいくら?", [["2,400円", "2400円", "2,400"]]),
    ("社内の打合せのための出張を申請する前に、何を確認する必要がある?", [["オンライン会議"], ["所属長"]]),
    ("領収書をなくして支払証明書を出すとき、いつまでに提出すればいい?", [["7日以内", "7日"]]),
]


def v2_docs(docs):
    out = []
    for d in docs:
        t = d["text"]
        for doc_id, old, new in EDITS:
            if doc_id == d["doc_id"]:
                n = t.count(old)
                assert n == 1, f"{doc_id}: {old!r} が本文に{n}回出てくる(1回のはず)"
                t = t.replace(old, new)
        out.append(dict(d, text=t))
    return out


def chunk_hash(c):
    return hashlib.sha256(c["text"].encode()).hexdigest()


def main():
    docs1 = load_docs(ROOT / "data" / "files" / "clean")
    docs2 = v2_docs(docs1)
    changed_docs = sorted({d2["doc_id"] for d1, d2 in zip(docs1, docs2) if d1["text"] != d2["text"]})

    c1 = [c for d in docs1 for c in struct(d, 800)]
    c2 = [c for d in docs2 for c in struct(d, 800)]
    hash1 = {chunk_hash(c) for c in c1}
    by_id1 = {c["id"]: chunk_hash(c) for c in c1}
    changed_by_id = [c for c in c2 if by_id1.get(c["id"]) != chunk_hash(c)]
    new_by_hash = [c for c in c2 if chunk_hash(c) not in hash1]
    print(f"文書 {len(docs1)}本中 {len(changed_docs)}本が変わった({changed_docs})")
    print(f"チャンク: v1 {len(c1)}件 → v2 {len(c2)}件")
    print(f"埋め直しが要る件数: id基準 {len(changed_by_id)}件 / 本文ハッシュ基準 {len(new_by_hash)}件")

    usd0, _ = llm.total_cost()
    emb = Embedder("text-embedding-3-large")
    old_idx = VectorIndex(c1, emb, tag="l22-embed")
    new_idx = VectorIndex(c2, emb, tag="l22-embed")
    byid1, byid2 = {c["id"]: c for c in c1}, {c["id"]: c for c in c2}

    print("\n--- 変更箇所についての質問 ---")
    stale_ok = updated_ok = 0
    for q, keys in QS:
        qa = {"question": q, "answer": {"keys": keys}}
        row = {}
        for name, idx, byid in (("古い索引", old_idx, byid1), ("入れ直した索引", new_idx, byid2)):
            ids = [i for i, _ in idx.search(q, k=5, tag="l22-ask")]
            res = answer(q, [byid[i] for i in ids], tag="l22-answer")
            row[name] = score_answer(qa, res["answer"])["correct"]
        stale_ok += row["古い索引"]
        updated_ok += row["入れ直した索引"]
        print(f"  {q[:30]}... 古い索引={row['古い索引']} 入れ直した索引={row['入れ直した索引']}")
    print(f"正解数: 古い索引 {stale_ok}/{len(QS)}  入れ直した索引 {updated_ok}/{len(QS)}")

    print("\n--- グラフの入れ直し ---")
    redo_docs = [d for d in docs2 if d["doc_id"] in changed_docs]
    new_triples = {d["doc_id"]: kg.extract(d, strict_names=True, tag="l22-extract") for d in redo_docs}
    print(f"全部抜き出し直すと {len(docs2)} 回のLLM呼び出しが要るところ、"
          f"変わった文書だけなら {len(redo_docs)} 回で済む")
    for doc_id, triples in new_triples.items():
        hit = [t for t in triples if "8条の2" in t["subject"]]
        if hit:
            print(f"  新しい条の抜き出し例: {hit[0]['subject']} -[{hit[0]['relation']}]-> {hit[0]['object']}")

    print(f"\n費用 ${llm.total_cost()[0] - usd0:.3f}")


if __name__ == "__main__":
    main()
