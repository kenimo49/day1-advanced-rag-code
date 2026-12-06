"""社内文書の検索とグラフをMCPサーバーにする(講23、stdio)。道具は3つ:
- search_docs: 社内文書をhybrid検索し、上位のチャンクを返す
- query_graph: 読み取り専用のCypherをグラフに投げる(書き込みの句は止める)
- graph_schema: グラフのスキーマを返す

Claude Desktop・Claude Codeなど、ふだん使うAIツールからこのサーバーを登録すると、
社内文書を道具として呼べるようになる(登録手順はdocs/setup-guide.md参照)。

`--vague` を付けると、道具の説明を素っ気ないものに差し替える(講23: 道具の説明を直す前の状態を
再現する。`l23/eval_tools.py` の「直す前」測定から呼ばれる)。

起動: python3 lessons/l23/mcp_server.py [--vague]
"""
import json
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import cypher  # noqa: E402
from course.chunk import struct  # noqa: E402
from course.loader import load_docs  # noqa: E402
from course.search import BM25Index, Embedder, VectorIndex, rrf  # noqa: E402

VAGUE = "--vague" in sys.argv

DESC = {
    "search_docs": (
        "文書を検索する。" if VAGUE else
        "ファーンライト株式会社の社内文書(規程・マニュアル・社内ポータルのお知らせ・FAQ)を検索し、"
        "関係するチャンクを返す。1か所に書いてあることを調べるのに使う。"
    ),
    "query_graph": (
        "グラフにクエリを投げる。" if VAGUE else
        "社内文書から作ったグラフ(Neo4j)に読み取り専用のCypherを投げ、結果の行をJSONで返す(最大30行)。"
        "「全部」「漏れなく」のような、条件に合うものを取りこぼさず集めるのに使う。"
        "スキーマはgraph_schemaで確かめる。chunksに入っているidはsearch_docsの結果のidと同じ。"
    ),
    "graph_schema": (
        "スキーマを返す。" if VAGUE else
        "グラフのノード・関係・プロパティの説明を返す。query_graphでCypherを書く前に必ず確かめる。"
    ),
}

mcp = FastMCP("fernlight-docs")
_state = {}


def _index():
    if not _state:
        docs = load_docs(ROOT / "data" / "files" / "dirty")
        chunks = [c for d in docs for c in struct(d, 800)]
        _state["index"] = VectorIndex(chunks, Embedder("text-embedding-3-large"), tag="l23-build")
        _state["bm25"] = BM25Index(chunks)
        uri = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
        user = os.environ.get("NEO4J_USER", "neo4j")
        password = os.environ.get("NEO4J_PASSWORD", "password")
        _state["driver"] = GraphDatabase.driver(uri, auth=(user, password))
    return _state


@mcp.tool(description=DESC["search_docs"])
def search_docs(query: str, k: int = 5) -> str:
    st = _index()
    ids = [c for c, _ in rrf(st["index"].search(query, k=10, tag="l23-search"), st["bm25"].search(query, k=10), top=min(k, 10))]
    return "\n\n".join(f"[{i}] ({st['index'].by_id(i)['file']})\n{st['index'].by_id(i)['text'][:1500]}" for i in ids)


@mcp.tool(description=DESC["query_graph"])
def query_graph(cypher_query: str) -> str:
    st = _index()
    rows, status = cypher.run(st["driver"], cypher_query)
    return json.dumps({"status": status, "rows": rows or []}, ensure_ascii=False)[:12000]


@mcp.tool(description=DESC["graph_schema"])
def graph_schema() -> str:
    return cypher.SCHEMA


if __name__ == "__main__":
    _index()
    mcp.run()
