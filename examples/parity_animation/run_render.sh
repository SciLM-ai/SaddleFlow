#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
# Render the parity animation (render_parity.py) from the three record_edges.py files, CPU only, one scene per CPU.
#   sbatch -p <cpu partition> --export=ALL,DATA=<dir with edges_*.pt>[,FFMPEG=<ffmpeg>][,PY=<python>][,FPS=20] \
#       examples/parity_animation/run_render.sh
# Run from the repository root. Outputs: $DATA/render/ (MP4, GIF, PDF stills, checks.txt).
set -euo pipefail
: "${DATA:?set DATA to the directory holding edges_stock.pt, edges_separation.pt and edges_uma_o3.pt}"
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export FFMPEG=${FFMPEG:-ffmpeg}
"${PY:-python}" -u "$REPO/examples/parity_animation/render_parity.py" --data-dir "$DATA" --fps "${FPS:-20}" \
    ${OUT_DIR:+--out-dir "$OUT_DIR"} ${SCENES:+--scenes "$SCENES"}
