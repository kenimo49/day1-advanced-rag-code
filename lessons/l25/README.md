# コードのグラフに質問する(講25)

`python3 lessons/l25/impact.py` を実行すると、この配布コード自体をグラフにして
「変えると響く関数」を引ける。

## 簡易版の限界の実例(この配布コードで実際に見つかったもの)

`impacted_by("course.llm.chat")` の結果に `course/loader.py: from_html` が入るが、実際には
`from_html` は `course.llm.chat` を呼んでいない。原因は名前の衝突:

```python
for t in soup(["script", "style"]):
    t.decompose()   # BeautifulSoup の Tag.decompose() (要素を削除するメソッド)
```

の `t.decompose()` が、呼び出しの解決(名前が1つに決まるときだけ採用する簡易ルール)によって
`lessons/l08/rewrite.py` の **自作の** `decompose()`(質問を分解する関数。こちらは中で
`llm.chat` を呼ぶ)に誤って結び付けられている。たまたま同じ「decompose」という名前が、
外部ライブラリのメソッドと自作の関数の両方にあったために起きた誤り。

コードのグラフも(講12の抜き取り検査と同じく)完璧ではない、という実例としてそのまま使う。
