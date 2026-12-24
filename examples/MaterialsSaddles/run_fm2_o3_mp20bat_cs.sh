#!/bin/bash
# Does mirror equivariance help on mp20bat? Models trained on mp20bat alone with FM2's training conditions (mover-set
# starts, the per-atom flag input, CoM alignment), as stock UMA-M, with conv-layer separation, and as the full uma_o3
# model. CS cluster paths. The recipe is the one of run_fm2_w2_oc22_cs.sh, on mp20bat.
#
# START picks where every arm starts:
#     fm2  (default) FM2's weights, fine-tuned: 10,000 steps, learning rate 5e-4 for the head and the backbone
#     uma  base UMA-M's backbone, with the time-FiLM, flag layers and velocity head new: 30,000 steps, learning rate
#          1e-3 for the head and the backbone. FM2 is tested as a reference only; the baseline is plain.
#
# The models (<start> is FM2 or UMA-M):
#     fm2      FM2 as released, no training (with START=uma a reference only, outside the comparison)
#     plain    <start> trained on mp20bat
#     cls      <start> with conv-layer separation, trained on mp20bat (--conv-layer-separation is the only difference
#              from plain): mirror-equivariant, UMA-M's architecture and no new parameters
#     o3       full uma_o3 (32 pseudo channels, 128 hidden pseudo channels, parity gate, paired l = 0 activation and
#              norm, parity head), its backbone started at the mirror-averaged <start> truncated to the pseudo
#              channels (symmetrised)
#     o3_zero  the same model with its pseudo channels started at zero (<start> with W2 dropped); not run by default
#
# What runs:
#     train    each arm: FM2's training conditions on mp20bat (one GPU, global batch 32), then export to <ckpt>/release
#     test     every model: mirror_test.py, then eval_connected_uncond.py, on the mp20bat test split, all with the
#              same seed (the same minima and the same starting noise)
#     compare  compare_connected.py over every model (the first arm is the baseline), then each model's mirror report
#
# Data: the cleaned mp20bat of the release's main branch (18,305 / 863 / 849 triplets; data_prep.py checks the
# counts), in $DATA/MaterialsSaddles_v4. submit downloads it there if it is missing.
#
# Where everything goes:
#     /bigtemp2/gqs7zr/saddleflow/ckpts/<START>_mp20bat_<arm>/release            the trained models
#     /bigtemp2/gqs7zr/saddleflow/results/<START>_o3_mp20bat/<model>/mirror/      report.txt
#     /bigtemp2/gqs7zr/saddleflow/results/<START>_o3_mp20bat/<model>/connected/   report.txt, results.csv, results.json
#     /bigtemp2/gqs7zr/saddleflow/results/<START>_o3_mp20bat/compare.txt          the final comparison
#     /bigtemp2/gqs7zr/saddleflow/results/<START>_o3_mp20bat/logs/                every job's .out and .err
#
# Run it once, from anywhere; it submits every job, each waiting for what it needs. Jobs run the code in REPO, so
# point REPO at a worktree that nothing else checks out while the jobs wait:
#     REPO=<worktree> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_cs.sh
#     REPO=<worktree> ARMS="plain o3" bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_cs.sh     # some arms only
#     START=uma REPO=<worktree> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_cs.sh           # from UMA-M
#
# A quick check of the whole chain, with its own output directories (suffix _smoke): 2 training steps of every arm
# on 8 triplets, on CPU nodes (UMA-M's optimizer state needs more memory than the small GPUs have), then the tests
# on 2 minima with 1 draw each on small GPUs:
#     SMOKE=1 REPO=<worktree> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_cs.sh
set -euo pipefail

# ---------------------------------------------------------------- the experiment's settings
START=${START:-fm2}
case "$START" in
    fm2) ARMS=${ARMS:-"plain cls o3"}
         STEPS=10000            # 320,000 records, 8.7 epochs of the 36,610 records
         LEARNING_RATE=5e-4     # head and backbone
         SAVE_EVERY=2500
         TRAIN_TIME=1-00:00:00 ;;
    uma) ARMS=${ARMS:-"plain o3"}
         STEPS=30000            # 960,000 records, 26 epochs
         LEARNING_RATE=1e-3     # head and backbone
         SAVE_EVERY=5000
         TRAIN_TIME=2-00:00:00 ;;
    *)   echo "START is fm2 or uma, not $START" >&2; exit 1 ;;
esac
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
    STEPS=2; GLOBAL_BATCH=1; LIMIT=(--limit-triplets 8); N_MINIMA_MIRROR=2; N_MINIMA_CONNECTED=2; N_EVALS=1; TAG=_smoke
else
    GLOBAL_BATCH=32     # records per step, all on one GPU
    LIMIT=()
    N_MINIMA_MIRROR=200
    N_MINIMA_CONNECTED=60
    N_EVALS=10          # rollouts per minimum: enough to count distinct saddles per minimum
    TAG=
fi
EMA_DECAY=$(awk -v s=$STEPS 'BEGIN { d = 1 - 50 / s; print (d > 0 ? d : 0) }')     # 1 - 50 / STEPS
SEED=0
SELLA_ETA=5e-3          # Sella's finite-difference step (A)
WORKERS=4               # Sella processes per test job (4 fit a 20 GB GPU next to a uma_o3 model)

# ---------------------------------------------------------------- where things are
REPO=${REPO:-/u/gqs7zr/SaddleFlow}
PYTHON=/u/gqs7zr/.conda/envs/saddleflow/bin/python
SCRIPT=$REPO/examples/MaterialsSaddles/run_fm2_o3_mp20bat_cs.sh
DATA=/bigtemp2/gqs7zr/saddleflow
CACHE=/bigtemp2/gqs7zr/cache

FM2_WEIGHTS=$CACHE/huggingface/hub/models--SciLM--SaddleFlow/snapshots/1d364ab8fc4de2d1d302ca892297df6567d3d90e
CKPTS=$DATA/ckpts$TAG
RESULTS=$DATA/results/${START}_o3_mp20bat$TAG
INIT=()
[ "$START" = fm2 ] && INIT=(--init-weights "$FM2_WEIGHTS")

export MATERIALSSADDLES_ROOT=$DATA/MaterialsSaddles_v4
MP20BAT_TEST=$MATERIALSSADDLES_ROOT/mp20bat/test
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_HOME=$CACHE/huggingface HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export XDG_CACHE_HOME=$CACHE/xdg FAIRCHEM_CACHE_DIR=$CACHE/fairchem
SOFT_MODES=${SOFT_MODES:-/bigtemp2/gqs7zr/saddleflow/soft_modes/mp20bat_v4/modes}   # examples/MaterialsSaddles/soft_modes.py

O3=(--pseudo-channels 32 --pseudo-hidden-channels 128 --pseudo-gate parity --pseudo-scalar-act pair --pseudo-norm pair
    --pseudo-film-l0 none --head-pseudo)
arm_args() {
    case "$1" in
        plain)   ;;
        cls)     echo --conv-layer-separation ;;
        o3)      echo "${O3[@]}" --pseudo-start symmetrised ;;
        o3_zero) echo "${O3[@]}" --pseudo-start zero ;;
        soft)    echo --soft-modes "$SOFT_MODES" --soft-condition-k 4 --soft-condition-radius 5 ;;
        *)       echo "unknown arm $1 (plain, cls, o3, o3_zero, soft)" >&2; exit 1 ;;
    esac
}


# ---------------------------------------------------------------- train: fine-tune one arm, then export it
train() {
    local arm=$1
    local out=$CKPTS/${START}_mp20bat_$arm
    local gpus=${SLURM_GPUS_ON_NODE:-1}
    mkdir -p "$out"
    if [ -d "$out/release" ]; then echo "$out/release exists: $arm is trained"; return; fi
    # Run again after a time-limit kill, continue from the newest step checkpoint (same schedule and shuffle).
    local last resume=()
    last=$(ls -d "$out"/checkpoint_step_* 2>/dev/null | sort | tail -1 || true)   # zero-padded step numbers; none yet is fine
    [ -n "$last" ] && { resume=(--resume-from "$last"); echo "resuming from $last"; }

    # FM2's arguments (examples/FM2/train_fm2.sh), on one subset with the fine-tune's steps, batch and rates.
    local args=(
        --subsets mp20bat "${LIMIT[@]}"
        "${INIT[@]}" --output-dir "$out"
        --max-steps $STEPS --num-epochs 1000000 --batch-size $((GLOBAL_BATCH / gpus))
        --learning-rate $LEARNING_RATE --uma-lr $LEARNING_RATE --warmup-steps $((250 * gpus)) --ema-decay $EMA_DECAY
        --backbone uma-m-1p1 --mixed-precision no --grad-clip-norm 1.0 --loss-type huber --huber-delta 0.05
        --delta-endpoint-channels 0 --no-inject-force --no-dimer-residual --no-frozen-force-backbone
        --no-endpoint-features --eigenmode-aux-weight 0 --unfreeze-uma-all
        --early-time-film-blocks 0,1,2,3,4,5,6,7,8,9 --head-depth 3 --attn-layers 0
        --com-symmetric-loss --xt-target-correction --xt-perturb-sigma 0.05
        --mover-start-prob 1 --mover-thresh 0.5 --mover-sigma 0.3 --mover-u0-prob 0.5 --inject-flag
        --mover-all-prob 0.2 --mover-thresh-max 1.0 --mover-ball-prob 0.2 --mover-ball-rmin 3 --mover-ball-rmax 5
        --align-com --log-every 50 --save-every-steps $SAVE_EVERY --save-every-epochs 1000000 --val-every-steps 1000 --max-val-records 4000 --num-workers 4
        $(arm_args "$arm") "${resume[@]}"
    )
    [ "$SMOKE" = 1 ] && args+=(--device cpu --num-workers 0 --log-every 1)

    # One process per GPU; stop as soon as any fails (the others would wait on it forever).
    export MASTER_ADDR=localhost MASTER_PORT=$((30000 + SLURM_JOB_ID % 30000)) WORLD_SIZE=$gpus
    local pids=()
    for rank in $(seq 0 $((gpus - 1))); do
        RANK=$rank LOCAL_RANK=$rank "$PYTHON" -u examples/MaterialsSaddles/train.py "${args[@]}" &
        pids+=($!)
    done
    for _ in "${pids[@]}"; do
        if ! wait -n; then
            echo "a rank failed; stopping the others" >&2
            kill "${pids[@]}" 2>/dev/null || true
            exit 1
        fi
    done

    "$PYTHON" -u examples/MaterialsSaddles/export_pretrained.py --ckpt "$out/checkpoint_final" --out "$out/release"
    rm -rf "$out"/checkpoint_step_* "$out"/checkpoint_epoch_*   # intermediate checkpoints, up to 30 GB each; checkpoint_final stays
}


# ---------------------------------------------------------------- test: mirror test and connected-saddle evaluation
test_model() {
    local name=$1 model=$2
    shift 2                                       # the rest go to eval_connected_uncond.py, e.g. --soft-condition off

    [ "$SKIP_MIRROR" = 1 ] || "$PYTHON" -u examples/MaterialsSaddles/mirror_test.py --model "$model" --dataset "$MP20BAT_TEST" \
        --n_minima $N_MINIMA_MIRROR --seed $SEED --out-dir "$RESULTS/$name/mirror"

    "$PYTHON" -u examples/MaterialsSaddles/eval_connected_uncond.py --model "$model" --dataset "$MP20BAT_TEST" \
        --n_minima $N_MINIMA_CONNECTED --n_evals $N_EVALS --seed $SEED --eta $SELLA_ETA --workers $WORKERS \
        --out-dir "$RESULTS/$name/connected" "$@"
}


# ---------------------------------------------------------------- compare: every model side by side
compare() {
    local name runs=() models=$ARMS
    [ "$START" = fm2 ] && { runs=(fm2="$RESULTS/fm2/connected"); models="fm2 $ARMS"; }
    for name in $ARMS; do runs+=("$name=$RESULTS/$name/connected"); done
    {
        "$PYTHON" examples/MaterialsSaddles/compare_connected.py "${runs[@]}"
        for name in $models; do
            echo
            cat "$RESULTS/$name/mirror/report.txt"
        done
        if [ "$START" = uma ]; then
            echo; echo "REFERENCE ONLY, NOT PART OF THE COMPARISON: FM2 as released, trained on all four subsets"; echo
            cat "$RESULTS/fm2/connected/report.txt"; echo
            cat "$RESULTS/fm2/mirror/report.txt"
        fi
    } > "$RESULTS/compare.txt"
    cat "$RESULTS/compare.txt"
}


# ---------------------------------------------------------------- submit: every job, each after what it needs
submit() {
    local arm
    for arm in $ARMS; do arm_args "$arm" > /dev/null; done
    # The data, downloaded if missing; data_prep.py stops if the split sizes are not the release's.
    HF_HUB_OFFLINE=0 "$PYTHON" examples/MaterialsSaddles/data_prep.py --subset mp20bat

    mkdir -p "$RESULTS/logs" "$CKPTS"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err"
    local common="--nodes=1 --ntasks=1 --no-requeue --parsable $logs"
    local train_res test_res
    if [ "$SMOKE" = 1 ]; then
        train_res="--partition=cpu --cpus-per-task=16 --mem=160G --time=02:00:00"
        test_res="--partition=gpu --constraint=rtx_4000_ada|a4500 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00"
    else
        # About 39 GB of fp32 weights, gradients, Adam moments and EMA for uma_o3, so not a 48 GB A40.
        train_res="--partition=gpu --constraint=h100_94gb|a100_80gb --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=$TRAIN_TIME"
        test_res="--partition=gpu --constraint=rtx_4000_ada|a4500|a40 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=1-00:00:00"
    fi

    local job deps= p=mp20bat_${START}_
    job=$(sbatch $common $test_res --job-name=${p}test_fm2 "$SCRIPT" test fm2 fm2)
    echo "test   fm2 $job"
    deps+=:$job
    for arm in $ARMS; do
        job=$(sbatch $common $train_res --job-name=${p}train_$arm "$SCRIPT" train $arm)
        echo "train  $arm $job"
        job=$(sbatch $common $test_res --job-name=${p}test_$arm --dependency=afterok:$job \
            "$SCRIPT" test $arm "$CKPTS/${START}_mp20bat_$arm/release")
        echo "test   $arm $job"
        deps+=:$job
    done
    job=$(sbatch --partition=cpu --cpus-per-task=2 --mem=8G --time=00:30:00 $common --job-name=${p}compare \
        --dependency=afterok:${deps#:} "$SCRIPT" compare)
    echo "compare $job"
    echo "results: $RESULTS"
}


# ---------------------------------------------------------------- which stage this call runs
cd "$REPO"
case "${1:-submit}" in
    submit)  submit ;;
    train)   git log -1 --format="code: %h %s"; git status --short -uno | sed 's/^/  uncommitted: /'; train "$2" ;;
    test)    git log -1 --format="code: %h %s"; test_model "$2" "$3" "${@:4}" ;;
    compare) compare ;;
esac
