"""まるごと渡す方法(講18): 検索をせず、全文書をそのままコンテキストに入れて答えさせる。
文書が小さいうちは検索よりまるごと渡すほうが強いことが多いが、ある規模からは入力に入らなくなる。

規模は3つ: S(74本)・M(149本、S+追加分の半分)・L(224本、S+追加分全部)。費用が大きいので、
既定は S・M は50問、L は「入らない」ことを確かめるためだけに3問だけ回す。

使い方: python3 lessons/l18/full_context.py [--scale S|M|L] [--n 50]
"""
import argparse
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course import llm  # noqa: E402
from course.answer import ANSWER_SYS  # noqa: E402
from course.loader import load_docs, load_questions  # noqa: E402
from course.score import score_answer  # noqa: E402

MODEL = "gpt-5.4-mini"


def docs_for(variant, scale):
    docs = load_docs(ROOT / "data" / "files" / variant)
    if scale in ("M", "L"):
        add = load_docs(ROOT / "data" / "files" / f"{variant}_add")
        docs += add[: len(add) // 2] if scale == "M" else add
    return docs


def full_context(docs):
    parts = [f"[{d['doc_id']}] (出典: {d['title']})\n{d['text']}" for d in docs]
    return "\n\n".join(parts)


def ask(question, ctx):
    msg = f"【資料】\n{ctx}\n\n【質問】\n{question}"
    return llm.chat([{"role": "system", "content": ANSWER_SYS}, {"role": "user", "content": msg}],
                    model=MODEL, tag="l18-fullcontext")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["S", "M", "L"], default="S")
    ap.add_argument("--n", type=int, default=None, help="既定: S・Mは50問、Lは3問")
    args = ap.parse_args()
    n = args.n if args.n is not None else (3 if args.scale == "L" else 50)

    docs = docs_for("dirty", args.scale)
    ctx = full_context(docs)
    # 目安: この文書では1トークンあたり約1.3字(実測は下の「入力の実測」の行。日本語は英語より字数が少ない)
    print(f"規模{args.scale}: 文書 {len(docs)}本、コンテキスト {len(ctx):,}字(目安 {len(ctx) / 1.3:,.0f}トークン)")

    questions = [qa for qa in load_questions(ROOT / "data" / "queries", split="test") if "keys" in qa["answer"]]
    random.Random(0).shuffle(questions)
    questions = questions[:n]

    mark = llm.cost_mark()
    n_usage = llm.usage_count()
    ok, fail = 0, 0
    for qa in questions:
        try:
            text = ask(qa["question"], ctx)
        except Exception as e:
            fail += 1
            print(f"  入らなかった: {type(e).__name__}: {str(e)[:200]}")
            continue
        ok += 1
        r = score_answer(qa, text)
        qa["_correct"] = r["correct"]

    if ok:
        correct = sum(1 for qa in questions if qa.get("_correct")) / ok
        print(f"回答できた {ok}/{len(questions)}  正答率 {correct:.3f}")
        by_type = defaultdict(list)
        for qa in questions:
            if "_correct" in qa:
                by_type[qa["qtype"]].append(qa["_correct"])
        print("  型ごと: " + "  ".join(f"{t} {sum(v)}/{len(v)}" for t, v in sorted(by_type.items())))
        recs = llm.usage_after(n_usage, "l18-fullcontext")
        if recs:
            tin = [r["in"] for r in recs]
            print(f"入力の実測(API が返した値): 1問あたり 平均 {statistics.mean(tin):,.0f}トークン"
                  f"(1トークンあたり {len(ctx) / statistics.mean(tin):.2f}字)")
    print(f"入らなかった: {fail}/{len(questions)}")
    print(llm.cost_line(mark))


if __name__ == "__main__":
    main()
