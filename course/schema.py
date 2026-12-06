"""ナレッジグラフのオントロジー(講10): 何をノードにし、どんな関係を許すかを先に決める。

ファーンライト株式会社の社内文書(文書・条・表)と、そこに出てくる部署・社内システム・役職・話題を
ノードにする。関係は「文書に書かれている関係だけ」に絞り、このオントロジーに無い関係名は使わない。

ノード・関係の種類は `data/graph/nodes.parquet`・`edges.parquet`(正解の関係表)と同じ名前にそろえてある
ので、講11で LLM が抜き出した結果をそのまま講12で正解と照らせる。
"""

NODE_TYPES = {
    "Document": "社内文書 (就業規則・旅費規程など)",
    "Article": "文書の条・節・附則 (例: 旅費規程 第12条)",
    "Table": "文書の表 (別表など。例: 旅費規程 別表第1)",
    "Dept": "部署・拠点",
    "Role": "職位区分・役職",
    "System": "社内システム (例: 経費精算システム)",
    "Topic": "話題",
}

RELATIONS = {
    "REFERS_TO": "条・文書が別の条・表・文書を参照する",
    "OWNED_BY": "文書の所管部署 (文書 → 部署)",
    "USES_SYSTEM": "条・文書の手続きがそのシステムを使う",
    "APPLIES_TO": "表・条が役職・部署に適用される",
    "RENAMED_TO": "部署などの名前が変わった (旧 → 新)",
    "SUPERSEDES": "新しい版が古い版を置き換える (新 → 旧)",
    "OVERRIDES": "附則・別の規程が条・表を上書きする",
    "DEFINES": "表・条が役職・部署などを定める",
    "DEFINED_IN": "用語・話題が別の条・システムで定められる",
    "PART_OF": "一部である",
}

# 抜き出した関係1件の構造化出力スキーマ(講11)。evidence(根拠の文)・有効期間を持たせ、
# 「どの文書のどの段落から来たか」「いつからいつまで有効か」を後から追える形にする。
TRIPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "subject_type": {"type": "string", "enum": list(NODE_TYPES)},
                    "relation": {"type": "string", "enum": list(RELATIONS)},
                    "object": {"type": "string"},
                    "object_type": {"type": "string", "enum": list(NODE_TYPES)},
                    "evidence": {"type": "string"},
                },
                "required": ["subject", "subject_type", "relation", "object", "object_type", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["triples"],
    "additionalProperties": False,
}


def extract_prompt(strict_names):
    """strict_names=True だと、文書は文書名・条は「文書名 第N条」・表は「文書名 別表第N」・部署とシステムは
    正式名で書くよう指示する(略称「情シス」「精算くん」は使わない)。False だと文書の表記のまま写させる。
    講11で両方試し、名前の付け方で抜き出しの質がどう変わるかを見る。
    """
    types = "\n".join(f"- {k}: {v}" for k, v in NODE_TYPES.items())
    rels = "\n".join(f"- {k}: {v}" for k, v in RELATIONS.items())
    names = (
        "文書は文書名、条は「文書名 第N条」、表は「文書名 別表第N」、附則は「文書名 附則」。"
        "部署とシステムは正式名で書き、略称・通称(例: 情シス、精算くん)は使わない"
        if strict_names
        else "名前は文書に書かれている表記のまま写す"
    )
    return (
        "ファーンライト株式会社の社内文書1本から、次のオントロジーに沿って関係を抜き出してください。\n"
        f"ノードの種類:\n{types}\n"
        f"関係の種類(これ以外は使わない):\n{rels}\n"
        f"- 名前の付け方: {names}\n"
        "- 文書に書かれている関係だけを抜き出す。推測で足さない\n"
        "- evidence には根拠の文を本文から短く写す\n"
        "- 関係が無ければ空の配列を返す"
    )
