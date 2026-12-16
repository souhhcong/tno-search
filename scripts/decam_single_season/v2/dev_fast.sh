#!/bin/sh
set -eu
export TMPDIR="$PWD/data/v2/tmp" TNO_FIELD="$1" TNO_VERSION="fast"
seed="$2"
tag=_fakes120
if [ "$seed" = 0 ]; then tag=""; fi
dir=data/decam_single_season/v2/$1/fast/seed_$seed
mkdir -p "$(dirname "$dir")"
mkdir "$dir"
for name in "nightly$tag.npz" fakes.json; do
  ln -s "../../smooth/seed_$seed/$name" "$dir/$name"
done
{ time .venv/bin/python -B scripts/decam_single_season/v2/fast/s2_stack.py "$dir/nightly$tag.npz"
  time .venv/bin/python -B scripts/decam_single_season/v2/fast/s2_evaluate.py "$dir/nightly$tag.npz"
} > "$dir/run.log" 2>&1
grep -E 'recovered|^real|above score|within 2 arcsec' "$dir/run.log"
