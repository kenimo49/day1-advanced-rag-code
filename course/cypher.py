"""LLMが書いたCypherを安全に実行する部分(講19)。書き込み・管理系の句を含むものは実行しない
(読み取り専用セッションと二重で止める)。
"""
import json
import re

WRITE = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+dbms|CALL\s+apoc)\b", re.I)

SCHEMA = """ノード: どれも :F_Node と下の種類のラベルを持つ。共通のプロパティ: id, name, aliases(別名のリスト), valid_from, valid_to(有効期間、'YYYY-MM-DD'かnull), chunks(出どころの本文のidのリスト)
(:F_Doc)      社内文書(規程・マニュアル・お知らせ・FAQなど)。nameは文書名
(:F_Article)  文書の条・節・附則。nameは「文書名 第N条」の形
(:F_Table)    文書の表。nameは「文書名 別表第N」など
(:F_Dept)     部署・拠点。aliasesに略称・旧称
(:F_Role)     職位区分「1級」〜「4級」。aliasesに役職名(部長など)
(:F_System)   社内システム。aliasesに通称
(:F_Topic)    話題
(:F_Fact {subject, value, unit, source, valid_from, valid_to})  表や条に書かれた値
関係(どれもdoc, valid_from, valid_toを持つ):
(a)-[:REFERS_TO]->(b)      条・文書が別の条・表・文書を参照する
(a)-[:OWNED_BY]->(:F_Dept) 文書の所管部署
(a)-[:USES_SYSTEM]->(:F_System) 条・文書の手続きがそのシステムを使う
(a)-[:APPLIES_TO]->(b)     表・条が役職・部署に適用される
(a)-[:RENAMED_TO]->(b)     部署名などの改称(valid_fromが改称日)
(a)-[:SUPERSEDES]->(b)     新しい版が古い版を置き換える
(a)-[:OVERRIDES]->(b)      附則・別の規程が条・表を上書きする
(a)-[:DEFINES]->(b), (a)-[:DEFINED_IN]->(b), (a)-[:PART_OF]->(b)
(:F_Fact)-[:ABOUT]->(n)    値がどの表・条・役職のものか"""

EXAMPLES = """例1(全部挙げる): 「経費精算システムを使う手続きを全部」
MATCH (a)-[:USES_SYSTEM]->(sys:F_System) WHERE sys.name CONTAINS '経費精算' OR any(x IN sys.aliases WHERE x CONTAINS '経費精算')
RETURN labels(a)[1] AS kind, a.name AS name, a.chunks AS chunks LIMIT 50

例2(基準日で絞る): 「2025年3月時点の日当(1級)」
MATCH (f:F_Fact {subject: '日当/国内/1級'}) WHERE f.valid_from <= '2025-03-01' AND (f.valid_to IS NULL OR f.valid_to >= '2025-03-01')
RETURN f.value, f.unit, f.source"""


ORDER = re.compile(r"\bORDER\s+BY\b", re.I)
LIMIT = re.compile(r"\s+LIMIT\s+(\d+)\s*;?\s*$", re.I)


def run(driver, cy, timeout=10, limit=30):
    """読み取り専用で実行する。戻り値: (行のリスト or None, 状態文字列)。"""
    if WRITE.search(cy):
        return None, "blocked"
    ordered = bool(ORDER.search(cy))
    tail = None if ordered else LIMIT.search(cy)
    if tail:
        # ORDER BY の無い末尾の LIMIT は、Neo4j の中の置き方で「どの行が残るか」が変わる。
        # 外して全部受け取り、下で中身で並べてから同じ件数だけ取る
        cy, limit = cy[:tail.start()], min(limit, int(tail.group(1)))
    try:
        # notifications_min_severity="OFF": 非推奨の書き方などの警告を画面に出さない(結果は変わらない)
        with driver.session(default_access_mode="READ", notifications_min_severity="OFF") as s:
            rows = [r.data() for r in s.run(cy, timeout=timeout)]
        if not ordered:
            # ORDER BY の無い問い合わせは、行の並びが Neo4j の中の置き方で変わる(入れ直すと変わる)。
            # 上から limit 行を回答に渡すので、並びが変わると渡す中身もキャッシュのキーも変わる。中身で並べてそろえる
            rows.sort(key=lambda r: json.dumps(r, ensure_ascii=False, sort_keys=True, default=str))
        rows = rows[:limit]
        return rows, "ok" if rows else "empty"
    except Exception as e:
        return None, f"error:{type(e).__name__}"
