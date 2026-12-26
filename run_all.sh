#!/usr/bin/env bash
# Full pipeline for one experiment. Usage:
#   bash run_all.sh small                 # Burgers, base FNO, local smoke test (CPU, minutes)
#   bash run_all.sh small kdv large       # any (size, pde, model)
#   bash run_all.sh full burgers base     # real experiment (use a GPU for the training step)
set -euo pipefail
SIZE=${1:-small}
PDE=${2:-burgers}
MODEL=${3:-base}
ARGS="--pde $PDE --model $MODEL --size $SIZE"
SEEDS=$(python -c "from src import config as c; print(' '.join(map(str, c.SEEDS)))")
M=$(python -c "from src import config as c; print(c.N_ENSEMBLE)")
MCD=$(python -c "from src.experiment import Experiment as E; print(int(E('$PDE','$MODEL','$SIZE').has_mcd))")
CK="checkpoints/$PDE/$MODEL/$SIZE"

echo "=== 0. tests ==="
python tests/test_solver.py
python tests/test_conformal.py

echo "=== 1. data ($PDE, $SIZE) ==="
[ -f "data/$PDE/$SIZE/meta.json" ] || python scripts/make_data.py --pde "$PDE" --size "$SIZE"

echo "=== 2. training ($PDE-$MODEL) ==="
for s in $SEEDS; do
  for m in $(seq 0 $((M - 1))); do
    [ -f "$CK/seed$s/ens$m.pt" ] || python scripts/train.py $ARGS --seed "$s" --member "$m"
  done
  if [ "$MCD" = "1" ]; then
    [ -f "$CK/seed$s/mcd.pt" ] || python scripts/train.py $ARGS --seed "$s" --mcd
  fi
done

echo "=== 3. predictions ==="
for s in $SEEDS; do python scripts/predict.py $ARGS --seed "$s"; done

echo "=== 4. evaluation and diagnostics (CPU) ==="
python scripts/run_eval.py $ARGS --ablations
python scripts/diagnostics.py $ARGS
python scripts/summarize.py --size "$SIZE"
echo "Done. Notebooks 02/03: set PDE=\"$PDE\", MODEL=\"$MODEL\", SIZE=\"$SIZE\"; notebook 04 compares all experiments."
