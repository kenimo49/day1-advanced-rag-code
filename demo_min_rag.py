"""最小のRAG デモ（テスト撮影用サンプル）

docs_source/ にある、公開を想定したダミーのAPIドキュメント3件に対して、
質問 → 検索 → 出典つき回答、という最小構成を実装する。

検索は文字2-gramの一致数によるスコアリングのみ（埋め込みモデルは未使用）。
本番の講座では、この search() をベクトル埋め込みによる類似度検索に
置き換えていく想定。
"""

import re
from dataclasses import dataclass
from pathlib import Path

DOCS_DIR = Path(__file__).parent / "docs_source"


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


def load_docs() -> list[Document]:
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        title_line, _, body = content.partition("\n")
        title = title_line.lstrip("#").strip()
        docs.append(Document(doc_id=path.stem, title=title, text=body.strip()))
    return docs


DOCS = load_docs()


def char_ngrams(text: str, n: int = 2) -> set[str]:
    chars = re.findall(r"[ぁ-んァ-ン一-龥A-Za-z0-9]", text)
    if len(chars) < n:
        return set(chars)
    return {"".join(chars[i : i + n]) for i in range(len(chars) - n + 1)}


def score(query: str, doc: Document) -> int:
    q_grams = char_ngrams(query)
    d_grams = char_ngrams(doc.title) | char_ngrams(doc.text)
    return len(q_grams & d_grams)


def search(query: str, k: int = 1) -> list[Document]:
    ranked = sorted(DOCS, key=lambda d: score(query, d), reverse=True)
    return ranked[:k]


def answer(query: str) -> None:
    top = search(query, k=1)[0]
    print(f"質問: {query}")
    print(f"出典: [{top.doc_id}] {top.title}")
    print(f"回答根拠: {top.text}")
    print("-" * 40)


if __name__ == "__main__":
    questions = [
        "APIキーの有効期限はどのくらいですか",
        "リクエストを送りすぎるとどうなりますか",
        "429エラーと500エラーのときは再試行していいですか",
    ]
    for q in questions:
        answer(q)
