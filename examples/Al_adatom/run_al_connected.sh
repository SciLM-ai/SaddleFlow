#!/bin/bash
# Distinct connected saddles on Al(100) + adatom: FM2 + flags against FM2 + flags + local soft modes, and the soft-mode
# model with its condition set to zero, on the same sample.py ball draws (seed 0; the same centre atom per draw).
# eval_connected_uncond.py on each model's first N endpoints, with the lowest-modes curvature and a 2 eV barrier limit
# (Al saddles reach ~1.45 eV), then connected_distinct.py pools the saddles and counts distinct structures and symmetry
# classes per model, with paired swap tests. Rivanna paths.
#
#     flags                FM2 fine-tuned on Al with flags        (run_al_conv_layer_separation.sh, plain, seed 42)
#     soft                 FM2 fine-tuned with flags + local soft modes, k 4, r 5 A, random condition per draw
#     soft_zero_condition  the soft model with the zero condition (run_al_soft_condition.sh, --soft-condition off)
#
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_connected.sh        # one eval job per run, then the count
#
# Launch from a pinned worktree (REPO defaults to the folder holding this script): a queued job runs whatever code
# REPO holds when it starts.
#
# Where everything goes (DATA=/scratch/gqs7zr/saddleflow):
#     $DATA/results/al_connected/<run>/           eval_connected_uncond.py output (report.txt, results.json, ...)
#     $DATA/results/al_connected/distinct.txt     connected_distinct.py on all three
#     $DATA/results/al_connected/logs/
set -euo pipefail

N=1000                  # draws per model, the same in each
HESSIAN=lowest
N_MODES=3
MAX_BARRIER=2.0         # eV
COUNT_BARRIER=1.0       # eV: also count only saddles this low (eval_connected_uncond.py's default limit)
WORKERS=8
EVAL_GPU="b200|rtxpro6000|a100_80gb"     # as sella_check.py's run (600 endpoints in 4 h)
EVAL_TIME=16:00:00      # ~0.5 GPU-min per endpoint expected: ~8-9 h for 1000
RUNS="flags soft soft_zero_condition"

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
PYTHON=/home/gqs7zr/.conda/envs/saddleflow/bin/python
SCRIPT=$REPO/examples/Al_adatom/run_al_connected.sh
DATA=/scratch/gqs7zr/saddleflow
CACHE=/scratch/gqs7zr/cache
RESULTS=$DATA/results/al_connected

export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/tmp
export HF_HOME=$CACHE/huggingface
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token

samples() {
    case "$1" in
        flags)               echo "$DATA/results/al_conv_layer_separation/plain/ball" ;;
        soft)                echo "$DATA/results/al_soft_condition/soft/random/ball" ;;
        soft_zero_condition) echo "$DATA/results/al_soft_condition/soft/off/ball" ;;
        *) echo "unknown run $1" >&2; exit 1 ;;
    esac
}
model() {
    case "$1" in
        flags) echo "$DATA/ckpts/al_fm2_ft_plain/release" ;;
        soft|soft_zero_condition) echo "$DATA/ckpts/al_fm2_ft_soft_k4_r5/release" ;;
    esac
}

evaluate() {
    local out=$RESULTS/$1
    nvidia-smi --query-gpu=name --format=csv,noheader
    [ -f "$out/endpoints.json" ] || "$PYTHON" -u examples/Al_adatom/connected_inputs.py --samples "$(samples "$1")" \
        --model "$(model "$1")" --n $N --out "$out"
    "$PYTHON" -u examples/MaterialsSaddles/eval_connected_uncond.py --model "$(model "$1")" \
        --dataset examples/Al_adatom/al_triplets.traj --n_evals $N --hessian $HESSIAN --n-modes $N_MODES \
        --max-barrier $MAX_BARRIER --workers $WORKERS --out-dir "$out"
}

count() {
    "$PYTHON" -u examples/Al_adatom/connected_distinct.py $(for r in $RUNS; do echo "$r=$RESULTS/$r"; done) \
        --barrier $COUNT_BARRIER --out "$RESULTS/distinct.txt"
}

submit() {
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
    mkdir -p "$RESULTS/logs"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err" ids=() j
    for r in $RUNS; do
        j=$(sbatch --account=$ACCOUNT --partition=gpu --nodes=1 --ntasks=1 --gres=gpu:1 --constraint="$EVAL_GPU" \
            --cpus-per-task=16 --mem=96G --time=$EVAL_TIME --no-requeue --parsable $logs --job-name=al_connected_$r \
            --export=ALL,REPO=$REPO,RUN=$r "$SCRIPT" evaluate)
        ids+=($j); echo "$r: eval $j -> $RESULTS/$r"
    done
    echo "count $(sbatch --account=$ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=16G \
        --time=01:00:00 --no-requeue --parsable $logs --job-name=al_connected_count \
        --dependency=afterok:$(IFS=:; echo "${ids[*]}") --export=ALL,REPO=$REPO "$SCRIPT" count) -> $RESULTS/distinct.txt"
}

cd "$REPO"
provenance() { echo "repo $REPO"; git log -1 --format="code: %h %s"; git status --short -uno | sed 's/^/  uncommitted: /'; }
case "${1:-submit}" in
    submit)   provenance; submit ;;
    evaluate) provenance; : "${RUN:?}"; evaluate "$RUN" ;;
    count)    provenance; count ;;
esac
