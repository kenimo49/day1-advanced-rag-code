"""自作のGraphRAG(Microsoft GraphRAGではない、講17〜18)。

- `build_graph`: 抜き出した関係(triples)を networkx のグラフにする
- `local_search`(講17): 質問に出てくる概念から1〜2段たどり、関係の行を集める。ベクトル検索の結果に
  足して使う(グラフだけで答えさせない)
- `communities`・`global_search`(講18): まとまりごとの要約を作り、全体を問う質問に map-reduce で答える
"""
import re

import networkx as nx

from . import llm
from .answer import build_context, profile_note
from .kg import norm

# 一般的すぎる語は質問の中の種(seed)にしない(「部署」「文書」などはどのグラフにもつながってしまう)
GENERIC = {"規程", "規則", "制度", "手続き", "申請", "部署", "文書", "システム", "条", "表", "会社", "社員"}


def build_graph(triples):
    """triples: `course.kg.extract()` が返す形({"subject","subject_type","relation","object","object_type","evidence"})
    のリスト。辞書の doc_id は問わないので、複数文書分をまとめて渡せる。
    """
    g = nx.MultiDiGraph()
    for t in triples:
        s, o = t["subject"].strip(), t["object"].strip()
        if not s or not o or s == o:
            continue
        g.add_edge(s, o, rel=t["relation"], evidence=t.get("evidence", ""))
        g.nodes[s].setdefault("type", t.get("subject_type"))
        g.nodes[o].setdefault("type", t.get("object_type"))
    return g


def find_seeds(question, g, max_seeds=4, alias=None):
    """質問の文字列に出てくるノード名を探す(長い名前を優先。短く出現頻度が高すぎる語は除く)。

    `alias`(表記 → グラフ上のノード名の辞書。`course.kg.alias_table()` 由来)を渡すと、
    別名(精算くん・EX など)で書かれた質問でも、正式名のノードを種にできる(講13で作った表をそのまま使う)。
    """
    q = norm(question)
    names = {norm(n): n for n in g.nodes}
    if alias:
        for a, canon in alias.items():
            if canon in names:
                names.setdefault(a, names[canon])
    found, taken = [], q
    for key in sorted(names, key=len, reverse=True):
        if len(key) < 2 or key in GENERIC or key not in taken:
            continue
        n = names[key]
        if n in found:
            continue
        found.append(n)
        taken = taken.replace(key, " ")
        if len(found) >= max_seeds:
            break
    return found


def local_search(question, g, hops=2, max_edges=30, alias=None):
    """質問の種から1〜2段たどり、関係の行を集める(講17)。

    戻り値: (seeds, 関係の行の文字列リスト, たどった辺(u, rel, v, 何段目)のリスト)。
    次数の小さい隣から優先することで、何にでもつながるノード(例: 「経費精算システム」)に
    引っぱられすぎないようにする。
    """
    seeds = find_seeds(question, g, alias=alias)
    edges, seen = [], set()
    frontier = list(seeds)
    for h in range(hops):
        nxt = []
        for n in frontier:
            if n not in g:
                continue
            nbr = [(n, v, d) for _, v, d in g.out_edges(n, data=True)] + \
                  [(u, n, d) for u, _, d in g.in_edges(n, data=True)]
            nbr.sort(key=lambda e: g.degree(e[1] if e[0] == n else e[0]))
            for u, v, d in nbr:
                key = (u, d["rel"], v)
                if key in seen:
                    continue
                seen.add(key)
                edges.append((u, d["rel"], v, h + 1))
                other = v if u == n else u
                if other not in seeds:
                    nxt.append(other)
        frontier = nxt[:10]
    sset = set(seeds)
    edges.sort(key=lambda e: (-(e[0] in sset and e[2] in sset), e[3]))
    edges = edges[:max_edges]
    lines = [f"{u} -[{r}]-> {v}" for u, r, v, _ in edges]
    return seeds, lines, edges


GRAPH_ANSWER_SYS = (
    "あなたは社内文書について答えるアシスタントです。【関係】は社内文書から抜き出した(主語 -[関係]-> 目的語)の一覧、"
    "【資料】はその出どころの本文です。これらだけを根拠に、日本語で簡潔に答えてください。"
    "資料の番号を[1]のように文末に付けてください。根拠が無いことは「資料に記載がありません」と答えてください。"
)


def answer_with_graph(question, lines, chunks, model="gpt-5.4-mini", tag="graph-answer", limit_chars=6000, seed_key="",
                      asker_profile=None, as_of=None):
    """検索結果(chunks)と、local_searchで集めた関係の行(lines)を一緒に渡して答える(講17)。
    グラフだけで答えさせず、ベクトル検索の結果と組み合わせて使う。

    asker_profile・as_of は `course.answer.answer` と同じく、回答の段でだけ渡す(講08・講09 と同じ条件)。
    """
    ctx, used = build_context(chunks, limit_chars=limit_chars)
    rel = "\n".join(lines[:40]) or "(なし)"
    msg = f"【関係】\n{rel}\n\n【資料】\n{ctx}\n\n【質問】\n{question}{profile_note(asker_profile, as_of)}"
    text = llm.chat([{"role": "system", "content": GRAPH_ANSWER_SYS}, {"role": "user", "content": msg}],
                    model=model, tag=tag, seed_key=seed_key)
    return {"answer": text, "context_ids": used}


# ---- グローバル検索(講18) ----

def communities(g, min_size=3, seed=0):
    """関係の向きを無視した無向グラフにして、Louvain法でまとまりに分ける。"""
    ug = nx.Graph()
    for u, v in g.edges():
        if ug.has_edge(u, v):
            ug[u][v]["weight"] += 1
        else:
            ug.add_edge(u, v, weight=1)
    return [sorted(c) for c in nx.community.louvain_communities(ug, weight="weight", seed=seed) if len(c) >= min_size]


def summarize_community(nodes, g, model="gpt-5.4-mini", tag="community"):
    """まとまりの中の関係の行から、まとまりが何についてのものかを要約する。"""
    sub = g.subgraph(nodes)
    lines = sorted({f"{u} -[{d['rel']}]-> {v}" for u, v, d in sub.edges(data=True)})[:120]
    return llm.chat(
        [{"role": "system", "content": "社内文書の概念どうしの関係の一覧から、このまとまりが何についてのものか、"
                                        "主な概念とその関係を日本語で5〜8文に要約してください。最初の1文でまとまりの名前を付けてください。"},
         {"role": "user", "content": "\n".join(lines)}],
        model=model, tag=tag,
    )


def global_search(question, summaries, model="gpt-5.4-mini", tag="global"):
    """map: 各まとまりの要約から質問に関係する点を抜き出す → reduce: まとめて答える(講18)。

    戻り値: (回答, 関係ありと判定されたまとまりの数)。
    """
    partial = []
    for s in summaries:
        t = llm.chat(
            [{"role": "system", "content": "【要約】が【質問】に関係するなら、答えに使える点を箇条書きで書いてください。"
                                            "関係しなければ「なし」とだけ書いてください。"},
             {"role": "user", "content": f"【要約】\n{s}\n\n【質問】\n{question}"}],
            model=model, tag=tag,
        )
        if not re.fullmatch(r"\s*なし[。]?\s*", t):
            partial.append(t)
    text = llm.chat(
        [{"role": "system", "content": "【メモ】は社内文書の各まとまりから集めた点です。これを使って【質問】に日本語で答えてください。"},
         {"role": "user", "content": "【メモ】\n" + "\n\n".join(partial[:30]) + f"\n\n【質問】\n{question}"}],
        model=model, tag=tag,
    )
    return text, len(partial)
