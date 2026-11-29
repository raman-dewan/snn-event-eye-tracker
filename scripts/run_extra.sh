#!/bin/bash
# Seed replicates and the recurrent variant (same participant-level split, different training seeds),
# then the ablations. Jobs run one after another (the 4 GB GPU cannot hold two at once).
# Usage: bash scripts/run_extra.sh   (about 3 h on a GTX 1650)
set -e
run() { [ -f "results/runs/$2/summary.json" ] || python scripts/train.py --config "configs/$1.yaml" --set name="$2" "${@:3}"; }
run snn_base snn_base_s1 seed=1
for s in 2; do
  run ann_baseline ann_baseline_s$s seed=$s
  run snn_base snn_base_s$s seed=$s
done
run snn_base snn_rec model.recurrent=true
python scripts/run_ablations.py --base configs/snn_base.yaml --epochs 12
