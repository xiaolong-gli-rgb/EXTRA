#!/bin/bash
set -euo pipefail

LEARNING_RATES=(1e-4)
DROPOUTS=(0.01)
BATCH_SIZES=(64)
EPOCHS=(101)
SEEDS=(11 12 13 14 15)

for LR in "${LEARNING_RATES[@]}"; do
    for DROP in "${DROPOUTS[@]}"; do
        for BS in "${BATCH_SIZES[@]}"; do
            for EPOCH in "${EPOCHS[@]}"; do
                for SEED in "${SEEDS[@]}"; do
                    NOTE="lr${LR}_drop${DROP}_bs${BS}_ep${EPOCH}_seed${SEED}"
                    python EXTRA_train.py \
                        --datasetName mosei \
                        --lr "${LR}" \
                        --dropout "${DROP}" \
                        --batch_size "${BS}" \
                        --n_epochs "${EPOCH}" \
                        --seed "${SEED}" \
                        --note "${NOTE}"
                done
            done
        done
    done
done
