#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:-train}"

DATA_ROOT="${DATA_ROOT:-/home/liuhuan/nas/cmr_heart_models/datasets/my_dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-files_3d}"
RESULT_DIR="${RESULT_DIR:-results_3d_multihead}"
CHECKPOINT="${CHECKPOINT:-${OUTPUT_DIR}/best_model_3d_multihead.pth}"

SOURCE_ORDER="${SOURCE_ORDER:-2ch 4ch SA}"
NUM_CLASSES_JSON="${NUM_CLASSES_JSON:-{"2ch":3,"4ch":6,"SA":4}}"
INPUT_SIZE="${INPUT_SIZE:-64 160 160}"
BATCH_SIZE="${BATCH_SIZE:-1}"
EPOCHS="${EPOCHS:-200}"
LR="${LR:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-2}"

print_usage() {
  cat <<EOF
Usage:
  bash run_3d.sh train
  bash run_3d.sh test

Environment overrides (optional):
  DATA_ROOT      Dataset root with 2ch/4ch/sa subfolders
  OUTPUT_DIR     Train output directory (default: files_3d)
  RESULT_DIR     Test output directory (default: results_3d_multihead)
  CHECKPOINT     Checkpoint path for test (default: OUTPUT_DIR/best_model_3d_multihead.pth)
  INPUT_SIZE     e.g. "64 160 160"
  BATCH_SIZE     e.g. 1
  EPOCHS         e.g. 200
  LR             e.g. 1e-4
  NUM_WORKERS    e.g. 2
EOF
}

if [[ "$MODE" == "-h" || "$MODE" == "--help" ]]; then
  print_usage
  exit 0
fi

if [[ "$MODE" == "train" ]]; then
  echo "[run_3d] Start training"
  python train_3d_multihead.py \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --source-order $SOURCE_ORDER \
    --image-dirname image \
    --label-dirname seg \
    --num-classes-json "$NUM_CLASSES_JSON" \
    --input-size $INPUT_SIZE \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --epochs "$EPOCHS" \
    --lr "$LR"
elif [[ "$MODE" == "test" ]]; then
  echo "[run_3d] Start testing"
  python test_3d_multihead.py \
    --data-root "$DATA_ROOT" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$RESULT_DIR" \
    --source-order $SOURCE_ORDER \
    --image-dirname image \
    --label-dirname seg \
    --num-classes-json "$NUM_CLASSES_JSON" \
    --input-size $INPUT_SIZE
else
  echo "Unknown mode: $MODE"
  print_usage
  exit 1
fi
