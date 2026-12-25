#!/usr/bin/env python
"""Fetch the datasets and models at pinned revisions into $GRPO_PASSK_DATA and write
$GRPO_PASSK_DATA/data/manifest.json.

python scripts/fetch_assets.py [--models Qwen3-0.6B Qwen3-1.7B Qwen3-8B] [--local-models ~/models]

A model that already sits in --local-models is symlinked after its file sizes are checked against the Hub;
otherwise it is downloaded. Nothing here needs a GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

MODEL_REVS = {
    "Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
}
DATASETS = {
    "countdown": ("Jiayi-Pan/Countdown-Tasks-3to4", "408f70d177020686d34a56bba5952feb45aaaee4",
                  ["data/train-00000-of-00001.parquet"]),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              ["main/train-00000-of-00001.parquet", "main/test-00000-of-00001.parquet"]),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_dataset(name, repo, rev, files, root):
    out = []
    for rel in files:
        path = hf_hub_download(repo, rel, repo_type="dataset", revision=rev, local_dir=root / "data" / name)
        rows = pq.read_metadata(path).num_rows
        out.append({"file": str(Path(path).relative_to(root)), "rows": rows, "sha256": sha256(path)})
        print(f"{name}: {rel} rows={rows}")
    return {"repo": repo, "revision": rev, "files": out}


def fetch_model(name, rev, local_models, root):
    dest = root / "models" / name
    repo = f"Qwen/{name}"
    local = local_models / name if local_models else None
    if local and local.is_dir():
        info = HfApi().model_info(repo, revision=rev, files_metadata=True)
        for s in info.siblings:
            if s.rfilename in (".gitattributes", "LICENSE"):
                continue
            p = local / s.rfilename
            if not p.exists() or p.stat().st_size != s.size:
                raise SystemExit(f"{p} does not match {repo}@{rev[:8]} (size {s.size}); not linking it")
        if not dest.is_symlink() and not dest.exists():
            dest.symlink_to(local.resolve())
        print(f"{name}: linked {local.resolve()} (sizes match the Hub)")
        return {"repo": repo, "revision": rev, "source": "symlink", "target": str(local.resolve())}
    snapshot_download(repo, revision=rev, local_dir=dest)
    print(f"{name}: downloaded to {dest}")
    return {"repo": repo, "revision": rev, "source": "hub"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["Qwen3-0.6B"], choices=sorted(MODEL_REVS))
    ap.add_argument("--local-models", type=Path, default=Path.home() / "models")
    args = ap.parse_args()

    root = Path(os.environ["GRPO_PASSK_DATA"])
    for sub in ("data", "models"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    manifest = {
        "datasets": {k: fetch_dataset(k, *v, root) for k, v in DATASETS.items()},
        "models": {m: fetch_model(m, MODEL_REVS[m], args.local_models, root) for m in args.models},
    }
    (root / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {root / 'data' / 'manifest.json'}")


if __name__ == "__main__":
    main()
