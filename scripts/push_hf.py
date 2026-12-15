#!/usr/bin/env python
"""Back up runs, evals and analysis to one private Hugging Face model repo.

python scripts/push_hf.py --repo <user>/grpo-passk runs/main evals/base evals/main-400 analysis --dry-run
python scripts/push_hf.py --repo <user>/grpo-passk runs/main/checkpoint-400

Paths are relative to $GRPO_PASSK_DATA (or absolute under it), and the repo mirrors that layout (runs/main/...,
evals/base/..., analysis/...), so `hf download <repo> --local-dir $GRPO_PASSK_DATA` restores it. One model repo with
subfolders is simpler than a model repo plus a dataset repo, and private is enforced: the script stops if the repo
turns out to be public. Only runs/, evals/, analysis/ and logs/ are accepted (hf/ is HF_HOME and may hold the token).
A checkpoint keeps only what evaluation needs (weights, configs, tokenizer, trainer_state); the Adam state
(optimizer.pt, about two thirds of a checkpoint), scheduler.pt and rng states never leave the disk, so a backup cannot
resume training. Pass run directories one by one: runs/ as a whole would be filtered as results and lose the weights,
so it is refused. Each line says how many files the filters skip. --dry-run lists the files and the total size and
makes no network call. The token comes from HF_TOKEN / HF_TOKEN_PATH (env.sh) and the proxy from HTTPS_PROXY; neither
is printed.
"""
import argparse
import os
from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import filter_repo_objects

CHECKPOINT = ["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json", "tokenizer*",
              "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
              "trainer_state.json"]
RUN = ["run_config.json", "log_history.json", "log_history.jsonl", *(f"checkpoint-*/{p}" for p in CHECKPOINT)]
RESULTS = ["*.json", "*.jsonl", "*.jsonl.gz", "*.csv", "*.txt", "*.log", "*.md", "*.png", "*.pdf", "*.svg"]
NEVER = ["*.pt", "*.pth", "*.bin", ".*", "*/.*"]  # optimizer.pt, scheduler.pt, rng_state*.pth, training_args.bin
TOP = {"runs", "evals", "analysis", "logs"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="a run dir, a checkpoint dir, evals/<tag>, analysis, or one file")
    ap.add_argument("--repo", required=True, help="e.g. <user>/grpo-passk; created private if missing")
    ap.add_argument("--data-root", default=os.environ.get("GRPO_PASSK_DATA"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.data_root:
        ap.error("set GRPO_PASSK_DATA (source env.sh) or pass --data-root")
    return args


def kind(path):
    if path.is_file():
        return "file"
    if path.name.startswith("checkpoint-") or (path / "trainer_state.json").exists():
        return "checkpoint"
    if (path / "run_config.json").exists() or any(path.glob("checkpoint-*")):
        return "run"
    return "results"


def plan(paths, data_root):
    """One entry per input path: what to upload from it and where it goes in the repo."""
    data_root = Path(data_root).resolve()
    entries = []
    for raw in paths:
        path = (data_root / raw).resolve()  # an absolute raw path stays as is
        if not path.exists():
            raise SystemExit(f"{path} does not exist")
        if path == data_root or not path.is_relative_to(data_root):
            raise SystemExit(f"{path} is not a path inside {data_root}")
        if path.relative_to(data_root).parts[0] not in TOP:
            raise SystemExit(f"{path} is not under {', '.join(sorted(TOP))}")
        k = kind(path)
        if k == "file":
            if any(fnmatchcase(path.name, p) for p in NEVER):
                raise SystemExit(f"{path.name} is never uploaded")
            files, rels = [(path.name, path.stat().st_size)], [path.name]
            allow = None
        else:
            if k == "results" and any(p.is_dir() for p in path.rglob("checkpoint-*")):
                raise SystemExit(f"{path} holds training runs; pass each run directory instead")
            allow = {"checkpoint": CHECKPOINT, "run": RUN, "results": RESULTS}[k]
            rels = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file())
            kept = filter_repo_objects(rels, allow_patterns=allow, ignore_patterns=NEVER)  # what upload_folder keeps
            files = [(r, (path / r).stat().st_size) for r in kept]
        entries.append({"local": path, "kind": k, "path_in_repo": path.relative_to(data_root).as_posix(),
                        "allow": allow, "files": files, "skipped": len(rels) - len(files)})
    return entries


def human(n):
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.2f} GB"


def main(argv=None):
    args = parse_args(argv)
    entries = plan(args.paths, args.data_root)
    total = 0
    for e in entries:
        size = sum(s for _, s in e["files"])
        total += size
        print(f"{e['path_in_repo']} ({e['kind']}): {len(e['files'])} files, {human(size)}, {e['skipped']} skipped")
        if args.dry_run and e["kind"] != "file":
            for rel, s in e["files"]:
                print(f"  {rel}  {human(s)}")
    print(f"total: {sum(len(e['files']) for e in entries)} files, {human(total)}"
          + (" (dry run, nothing uploaded)" if args.dry_run else f" -> {args.repo}"))
    if args.dry_run:
        return entries

    api = HfApi()
    api.create_repo(args.repo, private=True, exist_ok=True, repo_type="model")
    if not api.repo_info(args.repo, repo_type="model").private:
        raise SystemExit(f"{args.repo} is public; refusing to upload")
    for e in entries:
        if not e["files"]:
            print(f"skip {e['path_in_repo']}: nothing to upload")
        elif e["kind"] == "file":
            api.upload_file(path_or_fileobj=e["local"], path_in_repo=e["path_in_repo"], repo_id=args.repo,
                            repo_type="model", commit_message=f"backup {e['path_in_repo']}")
        else:
            api.upload_folder(repo_id=args.repo, folder_path=e["local"], path_in_repo=e["path_in_repo"],
                              repo_type="model", allow_patterns=e["allow"], ignore_patterns=list(NEVER),  # it appends
                              commit_message=f"backup {e['path_in_repo']}")
        print(f"uploaded {e['path_in_repo']}")
    return entries


if __name__ == "__main__":
    main()
