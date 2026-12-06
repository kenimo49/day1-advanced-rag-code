"""Word・Excel・PDF・HTML から本文を取り出す(講02で使う)。

配布物は会社で実際に使われる形そのもの: .docx・.xlsx・.pdf・.html。
ここで使う取り出し方は基準の1つで、正解ではない。採点は根拠の文字列で
照合するので、自分のやり方で取り出しても比べられる(Fernlight-RAG-Bench-ja
の `bench/extract.py` と同じ考え方)。
"""
import re
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document
from openpyxl import load_workbook


def _runs_text(el):
    parts = []
    for t in el.iter():
        if t.tag.endswith("}t"):
            parts.append(t.text or "")
        elif t.tag.endswith("}br"):
            parts.append("\n")
    return "".join(parts)


def from_docx(path):
    """本文の段落と表を、文書に出てくる順のまま1つのテキストにする。"""
    doc = Document(str(path))
    out = []
    for el in doc.element.body.iterchildren():
        tag = el.tag.split("}")[1]
        if tag == "p":
            text = _runs_text(el)
            if text.strip():
                out.append(text)
        elif tag == "tbl":
            for row in el.iter():
                if row.tag.endswith("}tr"):
                    cells = [_runs_text(c).replace("\n", " ")
                             for c in row.iterchildren() if c.tag.endswith("}tc")]
                    out.append(" | ".join(cells))
    return "\n".join(out)


def from_xlsx(path):
    """シートごとに見出しを付け、行を ` | ` 区切りの1行にする。"""
    wb = load_workbook(str(path), data_only=True)
    out = []
    for ws in wb.worksheets:
        out.append(f"[シート: {ws.title}]")
        for row in ws.iter_rows(values_only=True):
            cells = ["" if v is None else str(v) for v in row]
            if any(cells):
                out.append(" | ".join(cells).rstrip(" |"))
    return "\n".join(out)


def from_pdf(path):
    """`pdftotext -layout` で、表のレイアウトを保ったまま抜く。"""
    return subprocess.run(["pdftotext", "-layout", str(path), "-"], check=True,
                          capture_output=True, text=True).stdout


def from_html(path):
    """スクリプト・スタイルを除いてテキストだけにする。"""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    text = soup.get_text("\n")
    return re.sub(r"\n\s*\n+", "\n", text).strip()


READERS = {".docx": from_docx, ".xlsx": from_xlsx, ".pdf": from_pdf, ".html": from_html}


def load_docs(files_dir, doc_ids=None):
    """files_dir (例: data/files/dirty/。版ごとにサブフォルダが分かれている) の
    文書を doc_id ごとに読み込む。

    ファイル名は `D01_就業規則.docx` の形 (先頭が doc_id)。doc_ids を渡すと、
    その doc_id だけに絞る (講02の見本10本 D01〜D10 など)。
    """
    docs = []
    for f in sorted(Path(files_dir).iterdir()):
        if f.suffix not in READERS:
            continue
        doc_id = f.name.split("_")[0]
        if doc_ids is not None and doc_id not in doc_ids:
            continue
        title = f.stem.split("_", 1)[1] if "_" in f.stem else f.stem
        docs.append({"doc_id": doc_id, "file": f.name, "title": title, "text": READERS[f.suffix](f)})
    return docs


def load_questions(queries_dir, split="dev"):
    """`setup/fetch_fernlight.py` が取得した queries/<split>.parquet を読み込む。

    Hugging Face の BEIR 形式 (answer_keys・stale_keys・evidence が列になっている) を、
    講座で使う形 ({"qa_id", "question", ..., "answer": {"keys", "stale"}, "evidence"}) に変える。
    """
    import pyarrow.parquet as pq
    rows = pq.read_table(Path(queries_dir) / f"{split}.parquet").to_pylist()
    out = []
    for r in rows:
        answer = {"text": r["answer_text"]}
        if r["answer_keys"]:
            answer["keys"] = r["answer_keys"]
            answer["stale"] = r["stale_keys"]
        out.append({"qa_id": r["id"], "question": r["question"], "asker": r["asker"], "asker_profile": r["asker_profile"],
                   "as_of": r["as_of"], "qtype": r["qtype"], "dirt": r["dirt"], "answer": answer, "evidence": r["evidence"]})
    return out


if __name__ == "__main__":
    import sys
    files_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "data/files/dirty")
    docs = load_docs(files_dir)
    for d in docs:
        print(d["doc_id"], d["file"], len(d["text"]), "字")
