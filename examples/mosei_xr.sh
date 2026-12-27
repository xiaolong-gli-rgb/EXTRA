#!/bin/bash
set -euo pipefail

LR=1e-4
DROP=0.01
BS=64
EPOCH=101
SEEDS=(11 12 13 14 15)
ABLATIONS=(
    "TA_tca|--mods TAV --exp 1 --ea cross --ta tca --fusion smoe --gate 1"
)

for item in "${ABLATIONS[@]}"; do
    NAME="${item%%|*}"
    FLAGS="${item#*|}"
    for SEED in "${SEEDS[@]}"; do
        NOTE="${NAME}_seed${SEED}"
        python EXTRA_train.py \
            --datasetName mosei \
            --project_name "abl_${NAME}" \
            --lr "${LR}" \
            --dropout "${DROP}" \
            --batch_size "${BS}" \
            --n_epochs "${EPOCH}" \
            --seed "${SEED}" \
            --note "${NOTE}" \
            ${FLAGS}
    done
done
