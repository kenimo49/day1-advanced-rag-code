# Microsoft GraphRAG を動かす(講16)

自作のGraphRAG(講17〜18、`course/graphrag.py`)と比べる相手として、本家 Microsoft GraphRAG を
見本の10本(D01〜D10)で実際に動かした。`huggingface_hub` のバージョン衝突を避けるため、
`sentence-transformers` 同様に**別のvenvを使う**(README参照)。

## 手順

```bash
python3 -m venv ~/graphrag-venv   # この配布コードのvenvとは別にする
~/graphrag-venv/bin/pip install graphrag

mkdir -p ~/day1-graphrag && cd ~/day1-graphrag
~/graphrag-venv/bin/graphrag init --root .
```

`input/` に見本10本(D01〜D10)をテキストで置く(`course/loader.load_docs` で読み出して
`{doc_id}.txt` として書き出すだけでよい)。

`settings.yaml`(この講のもの一式を `lessons/l16/settings.yaml` に置いた)で変えたところ:

- `models.default_chat_model.model`: `gpt-4-turbo-preview` → `gpt-5.4-mini`(配布コードと同じモデル)
- `extract_graph.entity_types`: `[organization,person,geo,event]` → `[Document,Article,Table,Dept,Role,System,Topic]`(講10のオントロジーに合わせる)
- `prompts/extract_graph.txt` の **3. の指示「Return output in English」を削除**し、
  「入力と同じ言語で出力する(名前を訳さない)」に変更。**これが「名前を訳させない設定」**
  (そのままだと「経費精算システム」のような日本語の名前が英訳されて出てくる)

```bash
~/graphrag-venv/bin/graphrag index --root .
```

## 実測(12/6、見本10本)

- 費用: **$1.75**(チャット319回、入力594,395トークン・出力289,777トークン。埋め込みは数セント未満)。
  見本10本が想定($1前後)より少し高いのは、`community_reports` の生成が144回と多かったため
  (まとまりが細かく分かれ、階層レベルごとに作られる)
- 作成されたエンティティ: 572件、関係: 950件(`cache/graphrag/relationships.parquet`)、まとまり: 144個(3階層)
- **精算くん・EXが別ノードになるか**: なる。「経費精算システム」「精算くん」「EX」は3つの別ノードとして
  抜き出された。ただし完全に無関係のまま分かれるのではなく、GraphRAG自身が
  「経費精算システムは『精算くん』という名称で案内されている」という**関係(エッジ)**を
  それぞれの別名との間に作っていた。名寄せ(1つのノードにまとめる)はしないが、
  別名だという情報自体は失われていない、という中間的な結果
- 名前を訳させない設定の効果: エンティティの**名前**は日本語のまま保たれたが、一部の**説明文**
  (`EX` など英字名のエンティティ)は英語で書かれることがあった。名前と説明は別の生成ステップなので、
  名前だけ直しても説明の言語までは揃わない

## 出力

実行結果は `cache/graphrag/`(`entities.parquet`・`relationships.parquet`・`communities.parquet`・
`community_reports.parquet`)に置いた(配布物、計算し直さなくてよい)。
