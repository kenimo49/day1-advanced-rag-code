"""LLM と埋め込みの呼び出し。呼び出しごとに費用を記録し、同じ入力はキャッシュから返す
(収録のたびに同じ答えになる。受講者が自分で回したときの費用も抑えられる)。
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


def _put(key, value):
    with _lock:
        con = _db()
        con.execute("insert or replace into c values (?,?)", (key, json.dumps(value, ensure_ascii=False)))
        con.commit()
        con.close()


def _log(model, tag, tin, tout, sec, cached):
    pin, pout = PRICES.get(model, (0, 0))
    cost = 0.0 if cached else (tin * pin + tout * pout) / 1e6
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "tag": tag,
           "in": tin, "out": tout, "sec": round(sec, 2), "usd": round(cost, 6), "cached": cached}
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
    hit = _get(key)
    if hit:
        _log(model, tag, hit["in"], hit["out"], 0, True)
        return hit["text"]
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
    for s in range(0, len(todo), 128):
        batch = todo[s:s + 128]
        t0 = time.time()
        r = client().embeddings.create(model=model, input=[texts[i] for i, _ in batch])
        for (i, k), d in zip(batch, r.data):
            out[i] = d.embedding
            _put("e:" + k, d.embedding)
        _log(model, tag, r.usage.prompt_tokens, 0, time.time() - t0, False)
    return out


def total_cost(tag_prefix=""):
    usd, n = 0.0, 0
    if USAGE.exists():
        for line in open(USAGE):
            r = json.loads(line)
            if r["tag"].startswith(tag_prefix):
                usd += r["usd"]
                n += 1
    return usd, n
