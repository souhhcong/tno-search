#!/bin/zsh
# Fix the settings and file hashes, run the search, then check nothing changed. The target position is not used.
# Usage: PLANE_FIELD=ixion PLANE_ROOT=data/plane_ixion PLANE_RUN=blind zsh scripts/plane_blind.sh "2000 / 28978 Ixion"
set -e
cd "${0:A:h}/.."
D=$PLANE_ROOT/$PLANE_RUN
[[ -e $D ]] && { echo "$D already exists"; exit 1 }
[[ -e $PLANE_ROOT/truth.json ]] && { echo "target position already on disk"; exit 1 }
mkdir -p $D/code
F=(scripts/plane_fetch.py scripts/plane_detect.py scripts/plane_link.py scripts/plane_score.py scripts/plane_truth.py scripts/plane_coverage.py scripts/known_query.py $PLANE_ROOT/plan.json)
cp $F $D/code/
shasum -a 256 $F > $D/freeze.sha256
{ date -u +"Fixed %Y-%m-%dT%H:%M:%SZ, before the target position was looked up for these images"
  echo "Target: $1"
  echo "Recovered means: an accepted link with at least 4 nights within 2 arcsec of the JPL Horizons position."
  echo "Also reported: accepted links other than the target, and accepted links in 20 controls with each night shifted at random."
  grep -hE '^(SETTINGS|SNR|STATIC|BOX)' scripts/plane_detect.py scripts/plane_link.py } > $D/freeze.txt
chmod a-w $D/freeze.sha256 $D/freeze.txt
date
nice -n 15 .venv/bin/python -B scripts/plane_detect.py > $D/detect.log 2>&1 || { tail -5 $D/detect.log; exit 1 }
grep -E 'transients' $D/detect.log
date
nice -n 15 .venv/bin/python -B scripts/plane_link.py > $D/link.log 2>&1 || { tail -5 $D/link.log; exit 1 }
cat $D/link.log
shasum -a 256 -c $D/freeze.sha256 | grep -v ': OK' || echo "fixed files unchanged"
date
