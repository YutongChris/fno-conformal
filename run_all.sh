#!/usr/bin/env bash
# Full pipeline. Usage:
#   bash run_all.sh small     # local smoke test (CPU, a few minutes)
#   bash run_all.sh full      # real experiment (use a GPU for the training step)
set -euo pipefail
SIZE=${1:-small}
SEEDS=$(python -c "from src import config as c; print(' '.join(map(str, c.SEEDS)))")
M=$(python -c "from src import config as c; print(c.N_ENSEMBLE)")

echo "=== 0. conformal sanity tests ==="
python tests/test_conformal.py

echo "=== 1. data ($SIZE) ==="
[ -f "data/$SIZE/meta.json" ] || python scripts/make_data.py --size "$SIZE"

echo "=== 2. training ==="
for s in $SEEDS; do
  for m in $(seq 0 $((M - 1))); do
    [ -f "checkpoints/$SIZE/seed$s/ens$m.pt" ] || python scripts/train.py --size "$SIZE" --seed "$s" --member "$m"
  done
  [ -f "checkpoints/$SIZE/seed$s/mcd.pt" ] || python scripts/train.py --size "$SIZE" --seed "$s" --mcd
done

echo "=== 3. predictions ==="
for s in $SEEDS; do python scripts/predict.py --size "$SIZE" --seed "$s"; done

echo "=== 4. evaluation (CPU) ==="
python scripts/run_eval.py --size "$SIZE" --ablations
echo "Done. Open notebooks/02_main_results.ipynb (set SIZE = \"$SIZE\")."
