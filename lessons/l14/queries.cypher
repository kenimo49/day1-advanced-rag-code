// Cypher の早見表(講14)。lessons/l14/load.py を実行した後、Neo4j Browser
// (http://localhost:7474、setup/docker-compose.yml 参照)に貼って確かめる。

// ---- 基本: ノードを見る ----

// システムの一覧
MATCH (n:F_System) RETURN n.name, n.aliases;

// ---- 2段: 文書 → 所管部署 ----

MATCH (doc:F_Doc)-[:OWNED_BY]->(dept:F_Dept)
RETURN doc.name AS 文書, dept.name AS 所管部署
LIMIT 10;

// ---- 3段: ある条が使うシステムと、その条を参照している別の条 ----

MATCH (a:F_Article)-[:USES_SYSTEM]->(sys:F_System)
MATCH (a)<-[:REFERS_TO]-(other:F_Article)
RETURN a.name AS 条, sys.name AS システム, other.name AS 参照元
LIMIT 10;

// ---- 全部挙げる: 経費精算システムを使う手続きを全部 ----
// (別名「精算くん」「EX」「精算システム」は名寄せ済みの aliases プロパティで同じノードに入っている)

MATCH (a)-[:USES_SYSTEM]->(sys:F_System)
WHERE sys.name CONTAINS "経費精算"
RETURN labels(a)[1] AS 種類, a.name AS 名前;

// ---- 改称を関係でたどる(名寄せでまとめずに、時間で変わった名前は関係で持つ) ----

MATCH (old:F_Dept)-[:RENAMED_TO]->(new:F_Dept)
RETURN old.name AS 旧名, new.name AS 新名;

// ---- 基準日で絞る: ある項目の、ある時点で有効な値 ----
// (facts は F_Fact ノード。valid_from/valid_to が無い側は制限なしの意味)

MATCH (f:F_Fact {subject: "日当/国内/1級"})
WHERE f.valid_from <= "2026-01-01" AND (f.valid_to IS NULL OR f.valid_to >= "2026-01-01")
RETURN f.value AS 金額, f.unit AS 単位, f.source AS 出どころ;

// ---- 重複の確認: 一意制約が効いているか ----
// (制約が無いと、load.py を2回連続で実行しても DETACH DELETE で消してから入れ直すので重複しないが、
//  制約を外して「同じIDで複数回 CREATE」すると増える様子を講14で実演する)

MATCH (n:F_Node) RETURN count(n) AS ノード数;
MATCH (n:F_Node) WITH n.id AS id, count(*) AS c WHERE c > 1 RETURN id, c;
