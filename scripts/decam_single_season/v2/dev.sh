#!/bin/sh
set -eu
export TMPDIR="$PWD/data/v2/tmp" TNO_FIELD="$1" TNO_VERSION="$2"
seed="$3"
n=120
tag=_fakes120
if [ "$seed" = 0 ]; then n=0; tag=""; fi
dir=data/decam_single_season/v2/$1/$2/seed_$seed
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
run_step() {
  time .venv/bin/python -B scripts/decam_single_season/v2/"$@"
}
{ run_step s2_process.py --seed "$seed" --fakes "$n"
  run_step s2_stack.py "$dir/nightly$tag.npz"
  run_step s2_evaluate.py "$dir/nightly$tag.npz"
} > "$dir/run.log" 2>&1
tail -15 "$dir/run.log"
