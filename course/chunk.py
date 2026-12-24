"""文書をチャンク (検索・埋め込みの単位) に分ける(講02・講05)。

チャンクは dict: id・doc(doc_id)・file・text。
"""
import re

CHAPTER = re.compile(r"^第[0-9０-９一二三四五六七八九十]+章")
ARTICLE = re.compile(r"^第[0-9０-９一二三四五六七八九十百]+条")
CAPTION = re.compile(r"^（[^）]{1,25}）\s*$")
QA_HEAD = re.compile(r"^Q[.．]")
# 区切りの | が2つ以上ある行を表の行とみなす。先頭のセルが空の行(Excel の結合セルの続き。strip すると | から始まる)も拾う
TABLE_ROW = re.compile(r"^[^|\n]*(\s*\|\s*[^|\n]*){2,}$")


def fixed(doc, size=500, overlap=0):
    """文字数で区切るだけの、一番単純なやり方(講02)。"""
    text = doc["text"]
    chunks, i, n = [], 0, 0
    step = max(1, size - overlap)
    while i < len(text):
        chunks.append({"id": f"{doc['doc_id']}#{n}", "doc": doc["doc_id"], "file": doc["file"],
                       "text": text[i:i + size]})
        i += step
        n += 1
    return chunks


def _blocks(doc):
    """1文書を (見出しの道筋, 本文) のブロックに分ける。

    表(` | ` 区切りの行が3行以上続くところ)は1行=1ブロックにし、見出し行を付ける。
    章・条・注記・Q&A の頭でブロックを切る。
    """
    lines = doc["text"].split("\n")
    out, cur, chapter, i = [], [], "", 0

    def flush():
        body = "\n".join(cur).strip()
        if body:
            out.append((chapter, body))
        cur.clear()

    while i < len(lines):
        ln = lines[i]
        j = i
        while j < len(lines) and TABLE_ROW.match(lines[j].strip()):
            j += 1
        if j - i >= 3:
            cap = cur[-1].strip() if cur and len(cur[-1].strip()) <= 40 else ""
            flush()
            rows = [r.strip() for r in lines[i:j]]
            head, prev = (cap + "\n" if cap else "") + rows[0], None
            for r in rows[1:]:
                cells = [c.strip() for c in r.split("|")]
                if prev and not cells[0]:
                    cells[0] = prev
                prev = cells[0] or prev
                out.append((chapter + " > 表" if chapter else "表", f"{head}\n{' | '.join(cells)}"))
            i = j
            continue
        s = ln.strip()
        if CHAPTER.match(s) or re.match(r"^附\s*則", s):
            flush()
            chapter = s[:30]
        elif CAPTION.match(s) or QA_HEAD.match(s) or (ARTICLE.match(s) and not (cur and CAPTION.match(cur[-1].strip()))):
            flush()
        cur.append(ln)
        i += 1
    flush()
    return out


def struct(doc, size=800):
    """見出し(章・条・Q)で区切り、同じ章の中で size 字まで詰める。

    頭に [文書名 > 章] を付ける(出典が読める)。表は1行=1チャンクのまま残す(講05)。
    """
    res, n, buf, bchap = [], 0, [], None

    def emit(chap, body):
        nonlocal n
        head = " > ".join(x for x in (doc["title"], chap) if x)
        for k in range(0, len(body), 1500):
            res.append({"id": f"{doc['doc_id']}#s{n}", "doc": doc["doc_id"], "file": doc["file"],
                       "text": f"[{head}]\n{body[k:k + 1500]}"})
            n += 1

    for chap, body in _blocks(doc):
        if "表" in chap.split(" > ")[-1]:
            if buf:
                emit(bchap, "\n".join(buf)); buf = []
            emit(chap, body)
            continue
        if buf and (chap != bchap or sum(map(len, buf)) + len(body) > size):
            emit(bchap, "\n".join(buf)); buf = []
        buf.append(body); bchap = chap
    if buf:
        emit(bchap, "\n".join(buf))
    return res


def chunks_for(docs, kind):
    """kind = fixed<字数>(講02) / struct<字数>(講05)。docs は loader.load_docs() の結果。"""
    m = re.fullmatch(r"(fixed|struct)(\d+)", kind)
    if not m:
        raise ValueError(kind)
    fn, size = (fixed, int(m.group(2))) if m.group(1) == "fixed" else (struct, int(m.group(2)))
    out = []
    for d in docs:
        out += fn(d, size)
    return out
