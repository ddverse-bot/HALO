#!/usr/bin/env bash
# Experiment grid: Table 1 / Fig. 2a-b label sweeps and Table 2 (20% labels).
# Needs data/{seed,seediv,brainwave,case,swell}.npz (scripts/prepare_data.py). 5 seeds + source-val selection.
set -e
for t in case seediv brainwave swell; do
  python train.py --source seed --target $t                       # all label fractions
done
for pair in "seed seediv" "seediv seed" "brainwave seed" "case seed" "seed swell" "case swell"; do
  set -- $pair; python train.py --source $1 --target $2 --label_fracs 0.20
done
