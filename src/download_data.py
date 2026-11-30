"""Download 3i4K at pinned revisions.

Usage:  python -I src/download_data.py

Files go to data/raw/ (git-ignored; the corpus is not redistributed here).
A manifest with byte sizes and SHA-256 hashes is written to
results/data/download_manifest.json so a rerun can be checked byte for byte.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GITHUB_COMMIT, HF_REVISION, RAW, RESULTS, sha256_file, write_json  # noqa: E402

GH = f"https://raw.githubusercontent.com/warnikchow/3i4k/{GITHUB_COMMIT}/data/train_val_test"
HF = f"https://huggingface.co/datasets/wicho/kor_3i4k/resolve/{HF_REVISION}/data"

SOURCES = {
    "github/fci_train_val.txt": f"{GH}/fci_train_val.txt",
    "github/fci_test.txt": f"{GH}/fci_test.txt",
    "hf/train.parquet": f"{HF}/train-00000-of-00001.parquet",
    "hf/test.parquet": f"{HF}/test-00000-of-00001.parquet",
}


def main() -> None:
    manifest = {"github_commit": GITHUB_COMMIT, "hf_revision": HF_REVISION, "files": {}}
    for rel, url in SOURCES.items():
        dest = RAW / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            req = urllib.request.Request(url, headers={"User-Agent": "nlp-final-download"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
        manifest["files"][rel] = {"url": url, "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}
        print(f"{rel:28s} {dest.stat().st_size:>9,d} bytes")
    write_json(RESULTS / "data" / "download_manifest.json", manifest)


if __name__ == "__main__":
    main()
