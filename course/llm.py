"""LLM と埋め込みの呼び出し。呼び出しごとに費用を記録し、同じ入力はキャッシュから返す
(収録のたびに同じ答えになる。受講者が自分で回したときの費用も抑えられる)。

環境変数で、キャッシュの使い方を変えられる:
- `DAY1_CACHE_ONLY=1`: キャッシュに無い呼び出しで止める(API を呼ばない)。どのタグが外れたかを表示する。
  配布のキャッシュだけで台本どおりの値が出るかを、キーなしで確かめるときに使う
- `DAY1_NO_CACHE=1`: LLM の呼び出しでキャッシュを読まない(毎回 API を呼ぶ)。速さ・費用を公平に比べるとき(講20)。
  結果はキャッシュに足す(すでにある値は書き換えない)
"""
import hashlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from openai import BadRequestError, OpenAI

# USD / 100万トークン。OpenAI の公表価格は時々変わるので、使う前に自分の請求ページで確かめること
PRICES = {
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4": (2.50, 15.00),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "llm-cache.sqlite"
USAGE = ROOT / "cache" / "usage.jsonl"
_lock = threading.Lock()
_client = None


def client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def _db():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE, timeout=60)
    con.execute("create table if not exists c (k text primary key, v text)")
    return con


def _get(key):
    with _lock:
        con = _db()
        row = con.execute("select v from c where k=?", (key,)).fetchone()
        con.close()
    return json.loads(row[0]) if row else None


class CacheMiss(RuntimeError):
    """DAY1_CACHE_ONLY=1 のとき、キャッシュに無い呼び出しで上げる。"""


def _cache_only():
    return os.environ.get("DAY1_CACHE_ONLY") == "1"


def _no_cache():
    return os.environ.get("DAY1_NO_CACHE") == "1"


def _put(key, value):
    # 既にある値は書き換えない(DAY1_NO_CACHE=1 で呼び直しても、配布のキャッシュの値は残す)
    with _lock:
        con = _db()
        con.execute("insert or ignore into c values (?,?)", (key, json.dumps(value, ensure_ascii=False)))
        con.commit()
        con.close()


def _log(model, tag, tin, tout, sec, cached, **extra):
    pin, pout = PRICES.get(model, (0, 0))
    cost = 0.0 if cached else (tin * pin + tout * pout) / 1e6
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "tag": tag,
           "in": tin, "out": tout, "sec": round(sec, 2), "usd": round(cost, 6), "cached": cached, **extra}
    USAGE.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(USAGE, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def chat(messages, model="gpt-5.4-mini", tag="", json_schema=None, seed_key=""):
    """messages を投げて本文を返す(キャッシュ済みなら呼ばない)。json_schema を渡すと構造化出力にする。

    seed_key はキャッシュキーだけに混ぜる文字列(APIへは渡さない)。同じ質問を2回目も実際に
    呼び直したいとき(講21: 1問ごとの勝ち負けが回で入れ替わることを見せる)に、"run2" などの
    別の値を渡す。
    """
    params = {"model": model, "messages": messages}
    if model.startswith("gpt-5"):
        params["reasoning_effort"] = "none"
    if json_schema:
        params["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": "out", "schema": json_schema, "strict": True}}
    key = hashlib.sha256((json.dumps(params, ensure_ascii=False, sort_keys=True) + seed_key).encode()).hexdigest()
    hit = None if _no_cache() else _get(key)
    if hit:
        _log(model, tag, hit["in"], hit["out"], 0, True)
        return hit["text"]
    if _cache_only():
        raise CacheMiss(f"キャッシュに無い呼び出し: model={model} tag={tag}")
    t = time.time()
    for attempt in range(5):
        try:
            r = client().chat.completions.create(**params, timeout=120)
            break
        except BadRequestError:
            raise  # 入力が長すぎる等、やり直しても変わらない失敗はすぐに上げる(講18)
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt * 3)
    text = r.choices[0].message.content or ""
    sec = time.time() - t
    _put(key, {"text": text, "in": r.usage.prompt_tokens, "out": r.usage.completion_tokens})
    _log(model, tag, r.usage.prompt_tokens, r.usage.completion_tokens, sec, False)
    return text


def chat_json(messages, schema, **kw):
    return json.loads(chat(messages, json_schema=schema, **kw))


def embed(texts, model="text-embedding-3-small", tag=""):
    """API の埋め込み。1件ずつキャッシュする。"""
    out = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        k = hashlib.sha256(f"{model}\n{t}".encode()).hexdigest()
        v = _get("e:" + k)
        if v is None:
            todo.append((i, k))
        else:
            out[i] = v
    hits = len(texts) - len(todo)
    if hits:
        # キャッシュには埋め込みの値しか無く、トークン数は分からない。何件当たったかだけ残す
        # (usage.jsonl に埋め込みの行が無いと、呼んだかどうかが受講者に見えないため)
        _log(model, tag, 0, 0, 0, True, items=hits)
    if todo and _cache_only():
        raise CacheMiss(f"キャッシュに無い埋め込み: model={model} tag={tag} {len(todo)}件")
    for s in range(0, len(todo), 128):
        batch = todo[s:s + 128]
        t0 = time.time()
        r = client().embeddings.create(model=model, input=[texts[i] for i, _ in batch])
        for (i, k), d in zip(batch, r.data):
            out[i] = d.embedding
            _put("e:" + k, d.embedding)
        _log(model, tag, r.usage.prompt_tokens, 0, time.time() - t0, False, items=len(batch))
    return out


def total_cost(tag_prefix="", if_uncached=False):
    """usage.jsonl の費用の合計と件数。

    if_uncached=True なら、キャッシュに当たった呼び出しも「キャッシュが無かったら掛かった費用」で数える
    (キャッシュに当たっても入力・出力のトークン数は記録している)。埋め込みはキャッシュに当たると
    トークン数を記録しない(件数 items だけ)ので、この値には入らない(LLM の呼び出しぶん)。
    """
    usd, n = 0.0, 0
    if USAGE.exists():
        for line in open(USAGE):
            r = json.loads(line)
            if r["tag"].startswith(tag_prefix):
                if if_uncached and r.get("cached"):
                    pin, pout = PRICES.get(r["model"], (0, 0))
                    usd += (r["in"] * pin + r["out"] * pout) / 1e6
                else:
                    usd += r["usd"]
                n += 1
    return usd, n


def usage_count():
    """usage.jsonl の行数(`usage_after` と組で、ある処理のあいだの記録だけを読む)。"""
    return sum(1 for _ in open(USAGE)) if USAGE.exists() else 0


def usage_after(n, tag_prefix=""):
    """usage.jsonl の n 行目より後の記録(キャッシュに当たった呼び出しも、入力・出力のトークン数を持つ)。"""
    if not USAGE.exists():
        return []
    with open(USAGE) as f:
        rows = [json.loads(line) for i, line in enumerate(f) if i >= n]
    return [r for r in rows if r["tag"].startswith(tag_prefix)]


def cost_mark():
    """費用を測り始める印。`cost_line(mark)` と組で使う。"""
    return total_cost()[0], total_cost(if_uncached=True)[0]


def cost_line(mark):
    """mark からの費用を「費用 $実際(キャッシュが無かったら $X)」の1行にする。

    キャッシュに当たると実際の費用は0になる。台本で読み上げる費用(初めて回したときの費用)は括弧の側。
    """
    usd, usd_nc = total_cost()[0] - mark[0], total_cost(if_uncached=True)[0] - mark[1]
    return f"費用 ${usd:.3f}(キャッシュが無かったら ${usd_nc:.3f}、LLM の呼び出しぶん)"
