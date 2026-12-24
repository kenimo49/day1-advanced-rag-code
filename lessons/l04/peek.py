"""取り出したテキストを1本ずつ見る(講04)。形式ごとに「元のファイルにあって、テキストで消えたもの」も出す。

使い方:
  python3 lessons/l04/peek.py --formats [--scale S|L]      形式ごとの本数
  python3 lessons/l04/peek.py D02 [--lines 1-20]           取り出したテキスト(行番号つき)
  python3 lessons/l04/peek.py D02 --lost                   元のファイルにあった構造
      Word  : 見出しのスタイル(Heading 1・2)が付いていた段落
      Excel : 結合セルと、先頭のセルが空の行
      PDF   : ページの区切りと、ページ番号・ヘッダーの行
      HTML  : ナビ・フッターなど、本文の外の要素
"""
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from course.loader import READERS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import docs_for  # noqa: E402

DIRS = [ROOT / "data" / "files" / "dirty", ROOT / "data" / "files" / "dirty_add"]


def find(doc_id):
    for d in DIRS:
        for f in sorted(d.iterdir()):
            if f.name.split("_")[0] == doc_id:
                return f
    raise SystemExit(f"{doc_id} が見つからない")


def lost_docx(path):
    from docx import Document
    for p in Document(str(path)).paragraphs:
        if p.style.name.startswith("Heading") or p.style.name == "Title":
            print(f"  [{p.style.name}] {p.text[:40]}")


def lost_xlsx(path):
    from openpyxl import load_workbook
    for ws in load_workbook(str(path)).worksheets:
        print(f"  シート {ws.title}: 結合セル {', '.join(str(r) for r in ws.merged_cells.ranges) or 'なし'}")
        for row in ws.iter_rows():
            cells = [c.value for c in row]
            if cells[0] is None and any(v is not None for v in cells[1:]):
                print(f"  行{row[0].row}: 先頭のセルが空 → {' | '.join('' if v is None else str(v) for v in cells)[:50]}")


def lost_pdf(path):
    text = READERS[".pdf"](path)
    print(f"  ページの区切り: {text.count(chr(12))}か所")
    for i, ln in enumerate(text.split("\n"), 1):
        ln = ln.lstrip("\f")
        s = ln.strip()
        if re.fullmatch(r"[－\-–]\s*\d+\s*[－\-–]", s) or (s and ln.startswith(" " * 20) and "株式会社" in s):
            print(f"  {i:>3}行目: {s}")


def lost_html(path):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for t in soup.find_all(["nav", "header", "footer", "aside"]):
        print(f"  <{t.name}> {t.get_text(' ', strip=True)[:50]}")


LOST = {".docx": lost_docx, ".xlsx": lost_xlsx, ".pdf": lost_pdf, ".html": lost_html}


def main():
    if "--formats" in sys.argv:
        scale = sys.argv[sys.argv.index("--scale") + 1] if "--scale" in sys.argv else "L"
        docs = docs_for(scale)
        n = Counter(Path(d["file"]).suffix for d in docs)
        print(f"規模{scale}: {len(docs)}本  " + "  ".join(f"{k[1:]} {v}本" for k, v in n.most_common()))
        return
    path = find(sys.argv[1])
    text = READERS[path.suffix](path)
    print(f"{path.name}({path.suffix[1:]}、{len(text)}字)")
    if "--lost" in sys.argv:
        LOST[path.suffix](path)
        return
    lines = text.split("\n")
    a, b = 1, len(lines)
    if "--lines" in sys.argv:
        a, b = map(int, sys.argv[sys.argv.index("--lines") + 1].split("-"))
    for i in range(a, min(b, len(lines)) + 1):
        print(f"{i:>3}| {lines[i - 1]}")


if __name__ == "__main__":
    main()
