#!/bin/bash
# Copy checkpoint-400 (weights + Adam state) of a finished run into a new run directory, so that training can go on
# under a new run name, and set the save interval the continued run will use: a resume takes it from the checkpoint's
# trainer_state.json, not from --save-steps (2026-11-20, for the queue of scripts/pool2.sh).
#   bash scripts/continue_from.sh <source run> <new run> <save steps>
# Run after `source env.sh`. Does nothing when the new run already has a complete checkpoint, so the line can be
# queued again. The copy is made as checkpoint-400.tmp and gets its name only when it is whole; a failed copy is
# removed. The source run is not touched.
set -eu
[ $# = 3 ] || { echo "usage: continue_from.sh <source run> <new run> <save steps>" >&2; exit 2; }
for name in "$1" "$2"; do  # a run is one directory under runs/: no empty name, no path
  case $name in ''|.|..|*/*) echo "continue_from: '$name' is not a run name" >&2; exit 2;; esac
done
runs=${GRPO_PASSK_DATA:?source env.sh first}/runs
src=$runs/$1/checkpoint-400 dst=$runs/$2/checkpoint-400 save=$3
case $save in ''|*[!0-9]*|0*) echo "continue_from: <save steps> is a positive number, not '$save'" >&2; exit 2;; esac
[ "$1" != "$2" ] || { echo "continue_from: the new run needs another name than '$1'" >&2; exit 2; }
for state in "$runs/$2"/checkpoint-*/trainer_state.json; do
  step=${state%/trainer_state.json}
  step=${step##*/checkpoint-}
  case $step in ''|*[!0-9]*) continue;; esac  # checkpoint-400.tmp of a copy that was killed is not a checkpoint
  [ ! -f "$state" ] || exit 0
done
[ -f "$src/optimizer.pt" ] && [ -f "$src/trainer_state.json" ] ||
  { echo "continue_from: $src is not a resumable checkpoint (no optimizer.pt or no trainer_state.json)"; exit 1; }
[ ! -e "$dst" ] || { echo "continue_from: $dst exists and is not complete: remove it first"; exit 1; }
mkdir -p "$runs/$2"
rm -rf "$dst.tmp"
trap 'rm -rf "$dst.tmp"' EXIT
cp -rT "$src" "$dst.tmp"
python -c '
import json, sys
path, save_steps = sys.argv[1], int(sys.argv[2])
state = json.load(open(path))
state["save_steps"] = save_steps
open(path, "w").write(json.dumps(state, indent=2, sort_keys=True) + "\n")  # as transformers writes it
' "$dst.tmp/trainer_state.json" "$save"
mv -T "$dst.tmp" "$dst"
