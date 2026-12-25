# Day1「Advanced RAG実践」配布コード

架空企業ファーンライト株式会社の社内文書 (Fernlight-RAG-Bench-ja v0.2.0) を題材に、
RAG・ナレッジグラフ・GraphRAG を自分の手で動かして測る講座のコード。

- 講座: [Advanced RAG：RAGの評価・改善から、ナレッジグラフ・GraphRAGまで](https://coloso.jp/products/softwareengineer-imoto-jp?utm_source=github&utm_medium=repo&utm_campaign=day1-advanced-rag-code) (Coloso)
- 題材のデータセット: [Fernlight-RAG-Bench-ja](https://github.com/kenimo49/Fernlight-RAG-Bench-ja) ([Hugging Face](https://huggingface.co/datasets/kenimo49/Fernlight-RAG-Bench-ja))

## 構成

```
setup/      データの取得 (Hugging Face、タグ v0.2.0 固定)、Neo4j の docker compose
course/     講をまたいで育てる部品 (loader.py・chunk.py・search.py など)
lessons/    各講で叩く短いスクリプト (l01〜l25)
cache/      計算済みの埋め込み・rerank・LLM の結果 (Releases の day1-cache.zip を展開して置く。手順は docs/setup-guide.md の 6)
```

1講ごとではなく、実装のまとまりごとに `git tag lesson-XX` を打ってある
(`lesson-09`・`lesson-15`・`lesson-16`・`lesson-18`・`lesson-21`・`lesson-23`・`lesson-25`)。
途中からでも `git checkout lesson-18` のように該当するタグまで戻れる。

## 環境構築

手順を1つずつ丁寧に書いたもの(Windows/Mac)は [docs/setup-guide.md](docs/setup-guide.md) を参照。

- Python 3.11 以上
- システムの `pdftotext` (poppler-utils) が必要 (`course/loader.py` の PDF 取り込みで使う)。
  Ubuntu/WSL: `sudo apt install poppler-utils`、Mac: `brew install poppler`
- `pip install -r requirements.txt`
- データ取得: `python3 setup/fetch_fernlight.py` (`data/` 以下に保存、数十MB・数分)
- 講06・講07の一部(ローカル埋め込み ruri-v3-310m・rerank)は `sentence-transformers` が要る。
  通常の venv に入れた `huggingface_hub` (2系)と衝突することがあるので、別の venv を用意するか、
  `cache/` に配布された計算済みの値を読む運用にする。別の venv では transformers を4系に固定する
  (5系では ruri の埋め込みが崩れる。版は requirements.txt のコメントを参照)

## API キー

- `OPENAI_API_KEY` (講02〜9講以降の回答生成・埋め込み) を環境変数か `.env` に設定する
- 手に入れ方: platform.openai.com でアカウントを作り、API keys から発行。support.openai.com の請求設定で
  予算の上限(auto recharge オフ推奨)を決めておくと安心

## 費用の目安

- 全講を1回ずつ回したときの API 料金: 計測中 (講01で案内)
- 自分の文書で試す場合は、文書の量と質問数に応じて増える。小さく試してから広げる

## 自社の文書で試す

Fernlight の見本文書を自社の文書に入れ替えて試す手順は
[docs/replace-with-your-own-docs.md](docs/replace-with-your-own-docs.md) を参照。
