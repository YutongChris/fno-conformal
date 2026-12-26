#!/usr/bin/env bash
# One-time move of the original single-experiment layout (data/full, checkpoints/full, ...)
# to the per-experiment layout (data/burgers/full, checkpoints/burgers/base/full, ...).
# The original runs were Burgers with the base FNO. Safe to run twice; run from the repo root.
set -euo pipefail
for SIZE in full small; do
  [ -d "data/$SIZE" ]        && mkdir -p data/burgers        && mv "data/$SIZE" "data/burgers/$SIZE"               && echo "data/$SIZE -> data/burgers/$SIZE"
  [ -d "checkpoints/$SIZE" ] && mkdir -p checkpoints/burgers/base && mv "checkpoints/$SIZE" "checkpoints/burgers/base/$SIZE" && echo "checkpoints/$SIZE -> checkpoints/burgers/base/$SIZE"
  [ -d "preds/$SIZE" ]       && mkdir -p preds/burgers/base  && mv "preds/$SIZE" "preds/burgers/base/$SIZE"         && echo "preds/$SIZE -> preds/burgers/base/$SIZE"
  if [ -d "results/$SIZE" ]; then
    mkdir -p results/burgers/base
    if git ls-files --error-unmatch "results/$SIZE" >/dev/null 2>&1; then
      git mv "results/$SIZE" "results/burgers/base/$SIZE"
    else
      mv "results/$SIZE" "results/burgers/base/$SIZE"
    fi
    echo "results/$SIZE -> results/burgers/base/$SIZE"
  fi
done
echo "Layout migrated. The Burgers data are regenerated bit-identically by the new code, so nothing needs retraining."
