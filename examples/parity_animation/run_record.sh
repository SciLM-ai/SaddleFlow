#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
# Record the edge-frame tensors of one SaddleFlow release for the parity animation (record_edges.py). One GPU with
# 24 GB is enough. Pass the cluster's account and partition (and a matching --gres) on the sbatch line, e.g. Rivanna:
#   sbatch -A <account> -p gpu-mig --gres=gpu:1g.24gb:1 --export=ALL,MODEL=<release dir>,OUT=<file.pt> \
#       examples/parity_animation/run_record.sh
# Run from the repository root. PY: the Python with saddleflow's dependencies (default: python).
set -euo pipefail
: "${MODEL:?set MODEL to the release directory}" "${OUT:?set OUT to the output .pt file}"
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 SADDLEFLOW_FUSE_PARITY=0 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY:-python}" -u "$REPO/examples/parity_animation/record_edges.py" --model "$MODEL" --out "$OUT"
