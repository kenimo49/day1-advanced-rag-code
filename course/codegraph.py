"""コードをナレッジグラフにする(講24〜25)。Pythonのコードを標準の`ast`で読み、モジュール・
クラス・関数と、import・呼び出しの関係をグラフにする。

ノード名は「モジュール.関数」(例: `course.chunk.struct`)。呼び出しの解決は名前だけで行う
簡易版(動的な呼び出し・`getattr` 経由の呼び出しなどは拾えない)。
"""
import ast
from pathlib import Path

import networkx as nx


def module_name(path, root):
    rel = Path(path).relative_to(root).with_suffix("")
    return ".".join(rel.parts)


class _Visitor(ast.NodeVisitor):
    def __init__(self, mod, src):
        self.mod = mod
        self.src = src
        self.stack = []     # いま中にいるクラス・関数
        self.defs = []       # (名前, 種類, 行, ソース)
        self.calls = []      # (呼ぶ側, 呼ばれる名前の候補)
        self.imports = {}    # 別名 → 本当の名前

    def visit_Import(self, node):
        for a in node.names:
            self.imports[a.asname or a.name] = a.name

    def visit_ImportFrom(self, node):
        base = node.module or ""
        if node.level:  # from . import x / from .chunk import y
            pkg = self.mod.split(".")[:-node.level]
            base = ".".join(pkg + ([base] if base else []))
        for a in node.names:
            self.imports[a.asname or a.name] = f"{base}.{a.name}" if base else a.name

    def _def(self, node, kind):
        name = ".".join([self.mod] + self.stack + [node.name])
        self.defs.append((name, kind, node.lineno, ast.get_source_segment(self.src, node) or ""))
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node):
        self._def(node, "function")

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self._def(node, "class")

    def visit_Call(self, node):
        caller = ".".join([self.mod] + self.stack) if self.stack else self.mod
        f = node.func
        if isinstance(f, ast.Name):
            self.calls.append((caller, f.id))
        elif isinstance(f, ast.Attribute):
            parts = []
            while isinstance(f, ast.Attribute):
                parts.append(f.attr)
                f = f.value
            if isinstance(f, ast.Name):
                parts.append(f.id)
            self.calls.append((caller, ".".join(reversed(parts))))
        self.generic_visit(node)


def build(root, files, loose=False):
    """root: コードの基準ディレクトリ。files: 対象の.pyファイルのパスのリスト。"""
    g = nx.DiGraph()
    visitors = []
    for p in files:
        mod = module_name(p, root)
        src = Path(p).read_text()
        v = _Visitor(mod, src)
        v.visit(ast.parse(src))
        visitors.append(v)
        g.add_node(mod, kind="module", file=str(Path(p).relative_to(root)))
        for name, kind, line, code in v.defs:
            g.add_node(name, kind=kind, line=line, code=code, file=str(Path(p).relative_to(root)))
            parent = name.rsplit(".", 1)[0]
            g.add_edge(parent, name, rel="DEFINES")
    defs = {n for n, d in g.nodes(data=True) if d["kind"] != "module"}
    by_short = {}
    for n in defs:
        by_short.setdefault(n.rsplit(".", 1)[-1], []).append(n)
    for v in visitors:
        for alias, real in v.imports.items():
            if real in g or real.rsplit(".", 1)[0] in g:
                g.add_edge(v.mod, real if real in g else real.rsplit(".", 1)[0], rel="IMPORTS")
        for caller, callee in v.calls:
            target = _resolve(callee, v, g, by_short, loose)
            if target and caller in g and target != caller:
                g.add_edge(caller, target, rel="CALLS")
    # クラスを呼ぶ(インスタンスを作る)と__init__が動くので、クラス → __init__ の辺を足す
    for n, d in list(g.nodes(data=True)):
        if d["kind"] == "class" and f"{n}.__init__" in g:
            g.add_edge(n, f"{n}.__init__", rel="CALLS")
    return g


def _resolve(callee, v, g, by_short, loose=False):
    head, _, rest = callee.partition(".")
    if head in v.imports:  # importした名前から始まる
        cand = v.imports[head] + ("." + rest if rest else "")
        if cand in g:
            return cand
        if not loose:  # 外のライブラリ(np.linalg.normなど)は名前が同じでも自作の関数にしない
            return None
    local = f"{v.mod}.{callee}"
    if local in g:  # 同じモジュールの関数・クラス
        return local
    if head == "self" and rest:  # self.method → 同じクラスのメソッドを名前で探す
        name = rest.split(".")[-1]
        cands = [n for n in by_short.get(name, []) if n.startswith(v.mod + ".")]
        if len(cands) == 1:
            return cands[0]
    last = callee.split(".")[-1]  # obj.method → 名前が1つに決まるときだけ
    cands = by_short.get(last, [])
    if len(cands) == 1 and "." in callee:
        return cands[0]
    return None


def impacted_by(g, target):
    """targetを変えると響く関数: targetを(直接・間接に)呼んでいるもの(講25)。"""
    calls = nx.DiGraph((u, v) for u, v, d in g.edges(data=True) if d["rel"] == "CALLS")
    if target not in calls:
        return set()
    return set(nx.ancestors(calls, target))


def callees(g, src):
    return {v for _, v, d in g.out_edges(src, data=True) if d["rel"] == "CALLS"}
