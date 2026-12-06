"""mcp_server.pyをstdioで立ち上げ、MCPクライアントから道具の一覧を取り、gpt-5.4-miniに道具を渡して
答えさせる(講23)。どの道具を何回呼んだかと正答数を記録する。質問は1か所4問・複数か所2問・全部挙げる4問。

`--vague` を付けると、道具の説明を直す前(素っ気ない説明)で測る。直す前と後を両方回すと、
道具の説明で選ばれ方・正答数がどう変わるかが見える。

使い方: python3 lessons/l23/eval_tools.py [--vague]
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import llm  # noqa: E402
from course.loader import load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402

SYS = (
    "ファーンライト株式会社の社内問い合わせに、道具を使って社内文書を調べてから日本語で簡潔に答えてください。"
    "「全部」「漏れなく」と聞かれたら、まずgraph_schemaでグラフの形を確かめ、query_graphで条件に合うものを集め、"
    "search_docsで中身を確かめてください。調べても分からないことは推測せず「資料に記載がありません」と答えてください。"
)
oa = OpenAI()


def sample():
    qs = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if "keys" in qa["answer"]]
    out = [q for q in qs if q["qtype"] == "single"][:4]
    out += [q for q in qs if q["qtype"] == "multi_hop"][:2]
    out += [q for q in qs if q["qtype"] == "enumerate"][:4]
    return out


async def main():
    vague = "--vague" in sys.argv
    params = StdioServerParameters(command=sys.executable,
                                   args=[str(Path(__file__).resolve().parent / "mcp_server.py")] + (["--vague"] if vague else []),
                                   env=dict(os.environ), cwd=str(ROOT))
    rows = []
    usage = {"in": 0, "out": 0}
    async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        tools = (await s.list_tools()).tools
        oa_tools = [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.inputSchema}}
                    for t in tools]
        for qa in sample():
            msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": f"質問: {qa['question']}"}]
            calls = []
            m = None
            for _ in range(8):
                resp = oa.chat.completions.create(model="gpt-5.4-mini", messages=msgs, tools=oa_tools, reasoning_effort="none")
                usage["in"] += resp.usage.prompt_tokens
                usage["out"] += resp.usage.completion_tokens
                m = resp.choices[0].message
                msgs.append(m.model_dump(exclude_none=True))
                if not m.tool_calls:
                    break
                for tc in m.tool_calls:
                    out = await s.call_tool(tc.function.name, json.loads(tc.function.arguments or "{}"))
                    text = "".join(getattr(c, "text", "") for c in out.content)
                    calls.append(tc.function.name)
                    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": text})
            ans = m.content or "" if m else ""
            r = score_answer(qa, ans)
            rows.append({"qa_id": qa["qa_id"], "qtype": qa["qtype"], "correct": r["correct"], "tools": calls})
            print(qa["qa_id"], qa["qtype"], r["correct"], calls)

    correct = sum(row["correct"] for row in rows)
    total_calls = sum(len(row["tools"]) for row in rows)
    rec = llm._log("gpt-5.4-mini", "l23-mcp-eval", usage["in"], usage["out"], 0, False)
    print(f"\n道具の説明: {'直す前(--vague)' if vague else '直した後'}")
    print(f"正答 {correct}/{len(rows)}  道具の呼び出し回数 合計{total_calls}")
    print(f"費用 ${rec['usd']:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
