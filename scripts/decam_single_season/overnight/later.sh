#!/bin/zsh
# After the six regular fields: C3 and X3, then other-season checks of the six E1 candidates.
cd "${0:A:h}/../.."
say() { echo "$(date +%H:%M:%S) $*" | tee -a data/decam_single_season/overnight/log.txt }
until grep -q "ALL DONE" data/decam_single_season/overnight/log.txt; do sleep 20; done
for f in c3 x3; do
  for k in {1..5}; do
    [[ -f data/decam_single_season/overnight/$f/plan/plan.json ]] && break
    pgrep -f "overnight/plan.py" >/dev/null && { while pgrep -f "overnight/plan.py" >/dev/null; do sleep 20; done; continue }
    .venv/bin/python -B scripts/decam_single_season/overnight/plan.py $f
  done
  .venv/bin/python -B scripts/decam_single_season/overnight/pick.py $f 2>&1 | while read l; do say "$l"; done
done
.venv/bin/python -B scripts/decam_single_season/overnight/run.py all c3 x3
for t in t+01+05 t-01+03 t-01-01 t+04-02 t-02+01 t-02+05; do
  for k in 1 2 3; do
    .venv/bin/python -B scripts/decam_single_season/overnight/e1.py extra --tile $t --root cross_new_$t --fetch > data/decam_single_season/overnight/e1_$t.log 2>&1 && break
    say "E1 $t attempt $k failed"; sleep 60
  done
  say "E1 $t $(grep adjacent data/decam_single_season/overnight/e1_$t.log | tail -1)"
done
say "EVERYTHING DONE"
