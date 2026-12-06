"""Fernlight-RAG-Bench-ja v0.2.0 を Hugging Face から取ってくる。

タグ(v0.2.0)を固定しているので、データセット側が更新されても講座の数字は変わらない。
`data/` 以下に保存する(全体で数十MB、数分で終わる)。

使い方: python3 setup/fetch_fernlight.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "kenimo49/Fernlight-RAG-Bench-ja"
REVISION = "v0.2.0"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"


def main():
    path = snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION, local_dir=OUT)
    files_dir = Path(path) / "files"
    n = sum(1 for _ in files_dir.iterdir()) if files_dir.exists() else 0
    print(f"保存先: {path}")
    print(f"原本 (files/): {n} 件")


if __name__ == "__main__":
    main()
