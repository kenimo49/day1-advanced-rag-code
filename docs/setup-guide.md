# 環境構築の手順

受講者向け。Windows・Macの両方を載せる。

## 1. Python を入れる

- 3.11 以上が必要
- **Windows**: [python.org](https://www.python.org/downloads/) からインストーラをダウンロード。
  インストール時に「Add python.exe to PATH」に必ずチェックを入れる
- **Mac**: `brew install python@3.11`(Homebrewが無ければ先に [brew.sh](https://brew.sh/) の手順で導入)
- 確認: ターミナル(Mac)・コマンドプロンプトまたはPowerShell(Windows)で `python3 --version`
  (Windowsは `python --version` のことがある)

## 2. pdftotext (poppler-utils) を入れる

PDFからテキストを取り出す `course/loader.py` が使う。

- **Windows**: [poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/) の
  zipを展開し、`bin` フォルダを環境変数PATHに追加(システム環境変数の編集 → PATH → 追加)
- **Mac**: `brew install poppler`
- 確認: `pdftotext -v`

## 3. このリポジトリを取得する

```bash
git clone https://github.com/kenimo49/day1-advanced-rag-code.git
cd day1-advanced-rag-code
```

## 4. Python の仮想環境とパッケージ

```bash
python3 -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

講06・講07の一部(ローカル埋め込み ruri-v3-310m・rerank)を自分で動かしたい場合は、
別の仮想環境を用意して `pip install "sentence-transformers>=3,<5.2" "transformers>=4.48,<5" "huggingface_hub<1" protobuf sentencepiece` を入れる
(通常の環境に入れると、OpenAI連携側のパッケージと衝突することがある。transformers の5系では ruri の埋め込みが崩れて講06 の数字が大きく下がるので、4系に固定する)。配布された
`cache/` の計算済みの値を読むだけなら、この別環境は不要。

## 5. OpenAI の API キーを取り方

1. [platform.openai.com](https://platform.openai.com/) でアカウントを作る(法人で使う場合は
   「ビジネスとして購入」を選び、会社名・住所・納税者番号を入力する選択肢もある)
2. 左メニューの「Billing」で支払い方法を登録し、クレジットを追加する。**auto recharge(自動追加)は
   オフにしておく**と、使いすぎを防げる
3. 左メニューの「API keys」→「Create new secret key」でキーを発行。表示されるのはこの時だけなので、
   すぐにコピーする
4. リポジトリのルートに `.env` ファイルを作り、以下を書く(このファイルはgit管理しない):

```
OPENAI_API_KEY=sk-...
```

5. スクリプトを実行する前に、ターミナルで環境変数として読み込む:

```bash
# Mac/Linux
set -a && source .env && set +a
# Windows (PowerShell、.env を1行ずつ読む簡易版)
Get-Content .env | ForEach-Object { if ($_ -match '^(.+?)=(.+)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) } }
```

## 6. データを取得する

```bash
python3 setup/fetch_fernlight.py
```

`data/` 以下にFernlight-RAG-Bench-ja v0.2.0が保存される(数十MB、数分かかる)。

## 7. 動作確認

```bash
python3 lessons/l02/build_index.py
python3 lessons/l02/ask.py
```

「質問: ...」「回答: ...」が表示されれば成功。

## 8. Neo4j を起動する(講14以降)

Docker Desktop を入れた上で:

```bash
docker compose -f setup/docker-compose.yml up -d
```

- Neo4j Browser: <http://localhost:7474>(ユーザー名 `neo4j`、パスワード `password`。
  `setup/docker-compose.yml` の `NEO4J_AUTH` で変更できる)
- 止めるとき: `docker compose -f setup/docker-compose.yml down`(`-v` を付けるとデータも消える)
- パスワードを変えた場合は、スクリプト実行前に `NEO4J_PASSWORD` 環境変数も合わせる
  (既定は `bolt://127.0.0.1:7687` / `neo4j` / `password`。`NEO4J_URI`・`NEO4J_USER` も変更可)

## 費用について

- 講座の範囲(l02〜l09)を一通り動かした場合の目安は本リポジトリのREADMEを参照
- 自分の文書・質問を増やして試す場合は、文書の量・質問数に比例して増える。小さく試してから広げる
- OpenAIの「Usage」ページでいつでも使用量・残高を確認できる

## よくある詰まりどころ

| 症状 | 原因・対処 |
|---|---|
| `OPENAI_API_KEY` が無いと言われる | 手順5の環境変数読み込みをスクリプト実行の**たびに**やっていない(ターミナルを閉じるとリセットされる) |
| PDFの取り込みでエラー | `pdftotext` がPATHに無い。手順2を確認 |
| `huggingface_hub` のバージョンでエラー(sentence-transformers関連) | 通常の環境と講06・07のローカルモデル用環境を分けていない。手順4の別venvを使う |
| 日本語が文字化けする | ターミナルの文字エンコーディングをUTF-8に(Windowsは `chcp 65001`) |
