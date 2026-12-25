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

### 計算済みの値(cache/)を置く

講座で使う埋め込み・rerank の点数・LLM の回答は、計算済みの値を配っている。
[Releases](https://github.com/kenimo49/day1-advanced-rag-code/releases) から `day1-cache.zip`(約100MB)を落とし、
このリポジトリの直下で展開する。`cache/` フォルダができれば成功。

```bash
unzip day1-cache.zip     # Windows はエクスプローラーで「すべて展開」し、出てきた cache フォルダをリポジトリ直下に置く
```

- 置いておくと、講座と同じ質問・同じ設定の呼び出しは API を呼ばずに返る(費用 0円、待ち時間ほぼなし)
- 置かなくても動く。その場合は API の費用がかかり、講09 の測定は1回で70分以上かかる
- 自分の文書・質問に替えた分は、新しく計算して `cache/` に足される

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

## 9. 検索を MCP サーバーとして登録する(講23)

`lessons/l23/mcp_server.py` は、社内文書の検索(search_docs)・グラフへの問い合わせ(query_graph)・
グラフのスキーマ(graph_schema)の3つの道具を持つ MCP サーバー(stdio)です。先に手順8の Neo4j を起動し、
`python3 lessons/l14/load.py --with-chunks` でグラフを入れておきます。search_docs は質問の埋め込みに
OpenAI の API を使うので、API キーも渡します。

Python は手順4の仮想環境のものを**絶対パス**で指定します(登録先のツールは、このリポジトリの
仮想環境を有効にしてから起動されるとは限らないため)。

### Claude Code

```bash
# リポジトリの直下で(パスは自分の環境に合わせる)
claude mcp add fernlight -e OPENAI_API_KEY=$OPENAI_API_KEY -- \
  "$PWD/.venv/bin/python" "$PWD/lessons/l23/mcp_server.py"
claude mcp list   # fernlight が Connected になっていれば登録できている
```

Claude Code を起動し直し、「経費精算システムを使う手続きを全部教えて」のように聞くと、道具が呼ばれる様子が
画面に出ます。外すときは `claude mcp remove fernlight`。

### Claude Desktop

設定ファイル(Mac: `~/Library/Application Support/Claude/claude_desktop_config.json`、
Windows: `%APPDATA%\Claude\claude_desktop_config.json`)に次を足し、Claude Desktop を起動し直します。

```json
{
  "mcpServers": {
    "fernlight": {
      "command": "/path/to/day1-advanced-rag-code/.venv/bin/python",
      "args": ["/path/to/day1-advanced-rag-code/lessons/l23/mcp_server.py"],
      "env": {"OPENAI_API_KEY": "sk-..."}
    }
  }
}
```

- Neo4j のパスワードなどを変えた場合は、`env` に `NEO4J_URI`・`NEO4J_USER`・`NEO4J_PASSWORD` も足す
- 設定ファイルに API キーを直接書くので、このファイルを人に渡したり、リポジトリに入れたりしない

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
