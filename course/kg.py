"""ナレッジグラフの抜き出し・名寄せ・採点(講11〜13)。"""
import re
import unicodedata

from . import llm
from .schema import TRIPLE_SCHEMA, extract_prompt

LABEL = re.compile(r"(第\d+条(の\d+)?|別表第?\d+|附則|\d+節)")


def extract(doc, strict_names=False, model="gpt-5.4-mini", tag="kg-extract"):
    """文書1本(course.loader.load_docs の1件)から、オントロジーに沿って関係を抜き出す(講11)。"""
    msg = f"文書名: {doc['title']}\n\n{doc['text']}"
    out = llm.chat_json(
        [{"role": "system", "content": extract_prompt(strict_names)}, {"role": "user", "content": msg}],
        TRIPLE_SCHEMA, model=model, tag=tag,
    )
    return out["triples"]


# ---- 名寄せ(講13) ----

def norm(s):
    """表記ゆれの機械的な正規化: 全角半角、空白・かっこ・記号を落とす。"""
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"[\s・()（）「」『』\[\]【】]", "", s)


def doc_names(docs):
    """文書のタイトル → doc_id の表(抜き出し結果の「文書名」を doc_id に戻すのに使う)。"""
    return {norm(d["title"]): d["doc_id"] for d in docs}


def alias_table(nodes):
    """正解の関係表(nodes)の名前・別名 → 正式名の表(例: 精算くん → 経費精算システム)。

    講13の「別名の表で名寄せ」はこれを `key()` に渡すだけでできる。自分で抜き出した別名が
    あれば `extra` で追加できる。
    """
    table = {}
    for n in nodes.values():
        names = [n["name"]] + [a for a in (n["aliases"] or "").split(";") if a]
        for a in names:
            table.setdefault(norm(a), norm(n["name"]))
    return table


def key(name, kind, cur_doc, doc_names_table, alias=None):
    """抜き出した triple の subject/object を、正解の関係表と比べられるキーにする。

    - Document: doc_id が分かればそれ、分からなければ正規化した名前
    - Article/Table: 「文書名 第N条」のような表記を (文書, ラベル) に分ける(文書名が省かれていたら
      cur_doc で補う)
    - Role: 先頭の「職位区分」を落とす(データセット側の表記とそろえる)
    - それ以外(Dept/System/Topic): alias を渡せば正式名にそろえる
    """
    n = norm(name)
    if kind == "Document" or (n in doc_names_table and kind not in ("Dept", "System", "Role")):
        return ("D", doc_names_table.get(n, n))
    if kind in ("Article", "Table"):
        m = LABEL.search(n)
        label = m.group(1) if m else n
        prefix = n[: m.start()] if m else ""
        doc = doc_names_table.get(prefix, cur_doc if not prefix or prefix == norm(cur_doc) else prefix)
        return ("A", doc, label)
    if kind == "Role":
        n = re.sub(r"^職位区分", "", n)
    if alias:
        n = alias.get(n, n)
    return ("E", n)


def pred_keys(extracted, doc_names_table, alias=None):
    """抜き出し結果({doc_id: [triple, ...]})を、照合のキー → 最初に出てきた (doc_id, triple) の辞書にする(講12)。

    同じキーになる triple が複数あれば、最初の1件を残す(抜き取り検査で根拠の文を見せるため)。
    """
    out = {}
    for doc_id, triples in extracted.items():
        for t in triples:
            k = (key(t["subject"], t["subject_type"], doc_id, doc_names_table, alias), t["relation"],
                 key(t["object"], t["object_type"], doc_id, doc_names_table, alias))
            out.setdefault(k, (doc_id, t))
    return out


def gold_key(node_id, nodes):
    """正解の関係表(nodes/edges)側のノード id を、`key()` と同じ形のキーにする(講12の照合用)。"""
    n = nodes[node_id]
    if n["kind"] == "Document":
        return ("D", node_id[2:])
    if n["kind"] in ("Article", "Table"):
        doc = re.match(r"N_(D\d+)", node_id).group(1)
        m = LABEL.search(norm(n["name"]))
        return ("A", doc, m.group(1) if m else norm(n["name"]))
    return ("E", norm(n["name"]))


def score(pred, gold, by_relation=True):
    """pred / gold: (subject_key, relation, object_key) の集合。適合率・再現率・f1、関係ごとの内訳も返す(講12)。"""
    tp = pred & gold
    precision = len(tp) / len(pred) if pred else 0.0
    recall = len(tp) / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {"pred": len(pred), "gold": len(gold), "tp": len(tp),
           "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
    if by_relation:
        by = {}
        for r in {t[1] for t in pred | gold}:
            g = {t for t in gold if t[1] == r}
            p = {t for t in pred if t[1] == r}
            tp_r = p & g
            if g or p:
                by[r] = {"gold": len(g), "pred": len(p), "tp": len(tp_r),
                         "precision": round(len(tp_r) / len(p), 3) if p else 0.0,
                         "recall": round(len(tp_r) / len(g), 3) if g else 0.0}
        out["by_relation"] = by
    return out
