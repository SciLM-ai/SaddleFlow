#!/bin/bash
# Does mirror equivariance help on mp20bat? Models trained on mp20bat alone with FM2's training conditions (mover-set
# starts, the per-atom flag input, CoM alignment), as stock UMA-M, with conv-layer separation, and as the full uma_o3
# model. Rivanna paths (run_fm2_o3_mp20bat_cs.sh is the same experiment on the CS cluster). The recipe is the one of
# run_fm2_w2_oc22_cs.sh, on mp20bat.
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
#     modes    the soft modes of every mp20bat train and val minimum (soft_modes.py: full UMA-S-1.2 Hessian), in
#              SOFT_SHARDS jobs on any free GPU, small ones included; only with the soft arm, only for missing shards
#     train    each arm: FM2's training conditions on mp20bat (one GPU, global batch 32), then export to <ckpt>/release.
#              On Rivanna as a chain of PIECES jobs of 3 h (jobs over ~8 h wait weeks at low fairshare): each piece
#              resumes from the newest complete checkpoint, saves and stops 10 min before its limit, and the piece that finishes
#              cancels the rest of its chain
#     test     every model: mirror_test.py, then eval_connected_uncond.py, on the mp20bat test split, all with the
#              same seed (the same minima and the same starting noise). A chain of TEST_PIECES jobs of 4 h, each
#              resuming where the last stopped; the piece that finishes cancels the rest
#     compare  compare_connected.py over every model (the first arm is the baseline), then each model's mirror report
#
# Data: mp20bat of the release's reconverged_tighter branch (24,454 / 1,167 / 1,199 triplets; data_prep.py checks the
# counts), in $DATA/MaterialsSaddles_reconverged_tighter. submit downloads it there if it is missing.
#
# Where everything goes:
#     /scratch/gqs7zr/saddleflow/ckpts/<START>_mp20bat_<arm>/release            the trained models
#     /scratch/gqs7zr/saddleflow/results/<START>_o3_mp20bat/<model>/mirror/      report.txt
#     /scratch/gqs7zr/saddleflow/results/<START>_o3_mp20bat/<model>/connected/   report.txt, results.csv, results.json
#     /scratch/gqs7zr/saddleflow/results/<START>_o3_mp20bat/compare.txt          the final comparison
#     /scratch/gqs7zr/saddleflow/results/<START>_o3_mp20bat/logs/                every job's .out and .err
#
# Run it once, from anywhere, with the Slurm account to charge; it submits every job, each waiting for what it needs.
# Jobs run the code in REPO (default: the uma_o3_soft_modes worktree), so don't pull or switch it while they wait:
#     ACCOUNT=<allocation> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh
#     ACCOUNT=<allocation> ARMS="plain soft" bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh   # some arms only
#     START=uma ACCOUNT=<allocation> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh          # from UMA-M
#
# A quick check of the whole chain, with its own output directories (suffix _smoke): 2 training steps of every arm
# on 8 triplets, on CPU nodes (UMA-M's optimizer state needs more memory than the small GPUs have), then the tests
# on 2 minima with 1 draw each on small GPUs:
#     SMOKE=1 ACCOUNT=<allocation> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh
#
# The test chains and compare alone, e.g. to replace them while the training chains are queued (cancel the old ones
# first; each soft arm's tests wait for the last piece of its training chain):
#     ACCOUNT=<allocation> ARMS="soft soft10" bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh tests
#
# The soft modes alone (the shards still missing), e.g. ahead of the training:
#     ACCOUNT=<allocation> bash examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh modes
set -euo pipefail

# ---------------------------------------------------------------- the experiment's settings
START=${START:-fm2}
case "$START" in
    fm2) ARMS=${ARMS:-"plain cls o3"}
         STEPS=10000            # 320,000 records, 6.5 epochs of the 48,908 records
         LEARNING_RATE=5e-4     # head and backbone
         PIECES=12              # 3 h jobs; 15-24 GPU-hours expected, the rest are cancelled when it finishes
         SAVE_EVERY=500 ;;      # often enough that every 3 h piece saves several times
    uma) ARMS=${ARMS:-"plain o3"}
         STEPS=30000            # 960,000 records, 19.6 epochs
         LEARNING_RATE=1e-3     # head and backbone
         PIECES=32              # 3 h jobs; ~2 days expected
         SAVE_EVERY=500 ;;
    *)   echo "START is fm2 or uma, not $START" >&2; exit 1 ;;
esac
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then
    STEPS=2; PIECES=1; GLOBAL_BATCH=1; LIMIT=(--limit-triplets 8); N_MINIMA_MIRROR=2; N_MINIMA_CONNECTED=2; N_EVALS=1; TAG=_smoke
    LIMIT_MODES=(--limit 4); MODES_TIME=00:30:00; SOFT_SHARDS=1
else
    GLOBAL_BATCH=32     # records per step, all on one GPU
    LIMIT=()
    N_MINIMA_MIRROR=200
    N_MINIMA_CONNECTED=60
    N_EVALS=10          # rollouts per minimum: enough to count distinct saddles per minimum
    TAG=
    LIMIT_MODES=(); MODES_TIME=06:00:00
fi
EMA_DECAY=$(awk -v s=$STEPS 'BEGIN { d = 1 - 50 / s; print (d > 0 ? d : 0) }')     # 1 - 50 / STEPS
SEED=0
SELLA_ETA=5e-3          # Sella's finite-difference step (A)
WORKERS=4               # Sella processes per test job (4 fit a 20 GB GPU next to a uma_o3 model)
PIECE_TIME=03:00:00     # one training job of the chain (6 h jobs waited many hours in a busy week; 3 h ones backfill)
TEST_TIME=04:00:00      # one test job; a test (mirror, then 60 x 10 connected) should need 2-4 h on an A6000
TEST_PIECES=3           # test jobs per model; the one that finishes cancels the rest
PIECES=${PIECES_OVERRIDE:-$PIECES}
SOFT_SHARDS=${SOFT_SHARDS:-16}   # jobs for the train split's soft modes (~40 GPU-hours in all); the val split is one

# ---------------------------------------------------------------- where things are
REPO=${REPO:-/sfs/gpfs/tardis/home/gqs7zr/ai4mat/SaddleFlow_wkts/uma_o3_soft_modes}
PYTHON=/home/gqs7zr/.conda/envs/saddleflow/bin/python
SCRIPT=$REPO/examples/MaterialsSaddles/run_fm2_o3_mp20bat_rivanna.sh
DATA=/scratch/gqs7zr/saddleflow
CACHE=/scratch/gqs7zr/cache

FM2_WEIGHTS=$CACHE/huggingface/hub/models--SciLM--SaddleFlow/snapshots/1d364ab8fc4de2d1d302ca892297df6567d3d90e
CKPTS=$DATA/ckpts$TAG
RESULTS=$DATA/results/${START}_o3_mp20bat$TAG
INIT=()
[ "$START" = fm2 ] && INIT=(--init-weights "$FM2_WEIGHTS")

export MATERIALSSADDLES_ROOT=$DATA/MaterialsSaddles_reconverged_tighter MATERIALSSADDLES_REVISION=reconverged_tighter   # mp20bat only
MP20BAT_TEST=$MATERIALSSADDLES_ROOT/mp20bat/test
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/tmp
export HF_HOME=$CACHE/huggingface HF_HUB_OFFLINE=1 HF_TOKEN_PATH=$HOME/.cache/huggingface/token
# One compile cache per job: jobs started together raced on a shared Triton cache (a half-written kernel's .json).
export TRITON_CACHE_DIR=$CACHE/triton/${SLURM_JOB_ID:-local} TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor/${SLURM_JOB_ID:-local}
export XDG_CACHE_HOME=$CACHE/xdg FAIRCHEM_CACHE_DIR=$HOME/.cache/fairchem     # UMA's checkpoints are cached there
SOFT_MODES=${SOFT_MODES:-$DATA/soft_modes/mp20bat_reconverged_tighter/modes}   # examples/MaterialsSaddles/soft_modes.py

O3=(--pseudo-channels 32 --pseudo-hidden-channels 128 --pseudo-gate parity --pseudo-scalar-act pair --pseudo-norm pair
    --pseudo-film-l0 none --head-pseudo)
arm_args() {
    case "$1" in
        plain)   ;;
        cls)     echo --conv-layer-separation ;;
        o3)      echo "${O3[@]}" --pseudo-start symmetrised ;;
        o3_zero) echo "${O3[@]}" --pseudo-start zero ;;
        soft)    echo --soft-modes "$SOFT_MODES" --soft-condition-k 4 --soft-condition-radius 5 ;;
        soft10)  echo --soft-modes "$SOFT_MODES" --soft-condition-k 4 --soft-condition-radius 5 --soft-condition-fraction 0.1 ;;
        *)       echo "unknown arm $1 (plain, cls, o3, o3_zero, soft, soft10)" >&2; exit 1 ;;
    esac
}


# ---------------------------------------------------------------- train: fine-tune one arm, then export it
train() {
    local arm=$1
    local out=$CKPTS/${START}_mp20bat_$arm
    local gpus=${SLURM_GPUS_ON_NODE:-1}
    mkdir -p "$out"
    if [ -d "$out/release" ]; then echo "$out/release exists: $arm is trained"; cancel_rest "$out"; return; fi
    if [ -f "$out/FAILED" ]; then echo "an earlier piece of $arm failed, not retrying:" >&2; cat "$out/FAILED" >&2; cancel_rest "$out"; exit 1; fi
    [ "$SMOKE" = 1 ] || require_gpu "$out"
    # A piece stopped while saving leaves a checkpoint without meta.json (written last): drop it, then continue from
    # the newest step checkpoint (same schedule and shuffle).
    local d
    for d in "$out"/checkpoint_step_*; do
        [ -d "$d" ] && [ ! -f "$d/meta.json" ] && { echo "removing incomplete $d"; rm -rf "$d"; }
    done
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
    local pids=() pruner timed_out=0
    # Slurm sends USR1 10 min before the piece's limit (--signal=B:USR1@600); it is passed on to the trainer, which
    # saves a checkpoint after its current step and exits (training.STOP_EXIT_CODE), and the next piece resumes there.
    trap 'timed_out=1; echo "$(date): time limit near: the trainer saves and stops; the next piece resumes"; kill -USR1 "${pids[@]}" 2>/dev/null || true' USR1
    ( while sleep 300; do prune_checkpoints "$out"; done ) &       # step checkpoints are up to 30 GB each
    pruner=$!
    for rank in $(seq 0 $((gpus - 1))); do
        RANK=$rank LOCAL_RANK=$rank "$PYTHON" -u examples/MaterialsSaddles/train.py "${args[@]}" &
        pids+=($!)
    done
    for _ in "${pids[@]}"; do
        if ! wait -n; then
            if [ "$timed_out" = 1 ]; then                         # let every rank finish its save
                wait "${pids[@]}" 2>/dev/null || true
                stop_pruner "$pruner"
                exit 0
            fi
            kill "${pids[@]}" 2>/dev/null || true
            stop_pruner "$pruner"
            echo "a rank failed; stopping the others" >&2
            echo "$(date): job ${SLURM_JOB_ID:-} piece of $arm failed (not a time limit); see its log" > "$out/FAILED"
            cancel_rest "$out"
            exit 1
        fi
    done
    stop_pruner "$pruner"
    trap 'echo "$(date): time limit near; finishing the export"' USR1

    "$PYTHON" -u examples/MaterialsSaddles/export_pretrained.py --ckpt "$out/checkpoint_final" --out "$out/release"
    rm -rf "$out"/checkpoint_step_* "$out"/checkpoint_epoch_*   # intermediate checkpoints, up to 30 GB each; checkpoint_final stays
    cancel_rest "$out"
}

# Stop at once on a node whose GPU CUDA cannot start: the trainer and the tests would fall back to the CPU and sit
# there at 0 % GPU (it happened on udc-an36-1, "CUDA driver initialization failed"; RC cancels such jobs after 3 h).
# The rest of the chain (<dir>/chain_jobs) is kept off the node, and the next piece takes over; no FAILED marker.
require_gpu() {
    "$PYTHON" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null && return
    local node j cur
    node=$(hostname -s)
    echo "$(date): no usable GPU on $node (CUDA does not start); the next piece takes over, kept off $node" >&2
    for j in $(cat "$1/chain_jobs" 2>/dev/null); do
        [ "$j" = "${SLURM_JOB_ID:-}" ] && continue
        cur=$(scontrol show job "$j" 2>/dev/null | grep -oP 'ExcNodeList=\K\S+' || true)
        [ "$cur" = "(null)" ] && cur=
        scontrol update JobId="$j" ExcNodeList="${cur:+$cur,}$node" 2>/dev/null || true
    done
    exit 1
}

# Stop the checkpoint-pruning loop and its sleep.
stop_pruner() { pkill -P "$1" 2>/dev/null || true; kill "$1" 2>/dev/null || true; }

# Keep the two newest complete step checkpoints (meta.json is written last); one being written is never touched.
prune_checkpoints() {
    local old
    old=$(ls -d "$1"/checkpoint_step_*/meta.json 2>/dev/null | sort | head -n -2 | xargs -r -n1 dirname || true)
    [ -z "$old" ] || rm -rf $old
}

# Cancel the arm's other chain jobs (the ones still pending; finished ones are ignored).
cancel_rest() {
    local j
    for j in $(cat "$1/chain_jobs" 2>/dev/null); do
        [ "$j" = "${SLURM_JOB_ID:-}" ] || scancel "$j" 2>/dev/null || true
    done
}


# ---------------------------------------------------------------- modes: one shard of the soft modes
mode_shard() {
    local split=$1 shard=$2 n=$3
    mkdir -p "$SOFT_MODES"
    "$PYTHON" -u examples/MaterialsSaddles/soft_modes.py --subset mp20bat --split "$split" --out "$SOFT_MODES" \
        --shard "$shard" --num-shards "$n" "${LIMIT_MODES[@]}"
    touch "$SOFT_MODES/done_${split}_$(printf %03d "$shard")_of_$n"
}

# Submit the shards with no done marker and no job queued; prints the job ids of every unfinished shard (new or already
# queued), colon-separated, for the soft arms to wait on (nothing when all are done).
submit_modes() {
    local split n shard job ids=
    mkdir -p "$RESULTS/logs" "$SOFT_MODES"
    for split in train val; do
        n=$SOFT_SHARDS; [ "$split" = val ] && n=1
        for shard in $(seq 0 $((n - 1))); do
            [ -f "$SOFT_MODES/done_${split}_$(printf %03d "$shard")_of_$n" ] && continue
            job=$(squeue -u "$USER" -h -o "%i %j" | awk -v n="mp20bat_modes_${split}_$shard" '$2 == n {print $1; exit}')
            if [ -n "$job" ]; then                        # queued or running: wait for that job instead
                echo "modes  $split shard $shard of $n: already queued or running as $job" >&2
                ids+=:$job; continue
            fi
            # Any GPU: UMA-S on mp20bat cells fits a 20 GB card (soft_modes.py halves its batch on a large cell), so
            # the MIG slices (24 GB, at most 4 CPUs) and every type in the gpu partition qualify.
            job=$(sbatch --account=$ACCOUNT --partition=gpu,gpu-mig --gres=gpu:1 --cpus-per-task=4 --mem=32G \
                --time=$MODES_TIME --nodes=1 --ntasks=1 --no-requeue --parsable \
                --output="$RESULTS/logs/%x_%j.out" --error="$RESULTS/logs/%x_%j.err" \
                --job-name=mp20bat_modes_${split}_$shard "$SCRIPT" mode_shard "$split" "$shard" "$n")
            echo "modes  $split shard $shard of $n: $job" >&2
            ids+=:$job
        done
    done
    echo "${ids#:}"
}


# ---------------------------------------------------------------- test: mirror test and connected-saddle evaluation
# One piece of a test chain (TEST_PIECES jobs of TEST_TIME). Every piece picks up where the last one stopped: the
# mirror test is skipped once its report exists, and eval_connected_uncond.py skips the endpoints already in
# results.jsonl. The piece that finishes cancels the rest of its chain; a real failure writes FAILED and does too.
test_model() {
    local name=$1 model=$2
    shift 2                                       # the rest go to eval_connected_uncond.py, e.g. --soft-condition off
    local dir=$RESULTS/$name
    mkdir -p "$dir"
    if [ -f "$dir/connected/report.txt" ]; then echo "$name is tested"; cancel_rest "$dir"; return; fi
    if [ -f "$dir/FAILED" ]; then echo "an earlier piece of the $name test failed, not retrying:" >&2; cat "$dir/FAILED" >&2; cancel_rest "$dir"; exit 1; fi
    require_gpu "$dir"
    if run_tests "$name" "$model" "$@"; then cancel_rest "$dir"; return; fi
    echo "$(date): job ${SLURM_JOB_ID:-} of the $name test failed (not a time limit); see its log" > "$dir/FAILED"
    cancel_rest "$dir"
    exit 1
}

run_tests() {
    local name=$1 model=$2
    shift 2
    if [ "$model" != fm2 ] && [ ! -d "$model" ]; then echo "$model does not exist: training did not finish" >&2; return 1; fi

    if [ "${SKIP_MIRROR:-0}" != 1 ] && [ ! -f "$RESULTS/$name/mirror/report.txt" ]; then
        "$PYTHON" -u examples/MaterialsSaddles/mirror_test.py --model "$model" --dataset "$MP20BAT_TEST" \
            --n_minima $N_MINIMA_MIRROR --seed $SEED --out-dir "$RESULTS/$name/mirror" || return 1
    fi

    # A piece killed at its time limit can leave half a line at the end of results.jsonl: drop it before resuming.
    local rows=$RESULTS/$name/connected/results.jsonl
    if [ -s "$rows" ] && [ -n "$(tail -c 1 "$rows")" ]; then echo "dropping a half-written last row of $rows"; sed -i '$d' "$rows"; fi
    "$PYTHON" -u examples/MaterialsSaddles/eval_connected_uncond.py --model "$model" --dataset "$MP20BAT_TEST" \
        --n_minima $N_MINIMA_CONNECTED --n_evals $N_EVALS --seed $SEED --eta $SELLA_ETA --workers $WORKERS \
        --out-dir "$RESULTS/$name/connected" "$@" || return 1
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
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
    for arm in $ARMS; do arm_args "$arm" > /dev/null; done
    # The data, downloaded if missing; data_prep.py stops if the split sizes are not the release's.
    HF_HUB_OFFLINE=0 "$PYTHON" examples/MaterialsSaddles/data_prep.py --subset mp20bat
    local modes_jobs=
    case " $ARMS " in *" soft "*|*" soft10 "*) modes_jobs=$(submit_modes) ;; esac

    mkdir -p "$RESULTS/logs" "$CKPTS"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err"
    local common="--account=$ACCOUNT --nodes=1 --ntasks=1 --no-requeue --parsable $logs"
    local train_res test_res
    if [ "$SMOKE" = 1 ]; then
        train_res="--partition=standard --cpus-per-task=16 --mem=160G --time=02:00:00"
        test_res="--partition=gpu --constraint=a6000|a40 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:00:00"
    else
        # About 39 GB of fp32 weights, gradients, Adam moments and EMA for uma_o3, so not a 48 GB A40 or A6000. No
        # B200: it bills ~2.4x an A100 per hour against fairshare.
        train_res="--partition=gpu --constraint=a100_80gb|rtxpro6000 --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=$PIECE_TIME"
        test_res="--partition=gpu --constraint=a6000|a40 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=$TEST_TIME"
    fi

    local job deps= p=mp20bat_${START}_
    submit_tests fm2 fm2 ""
    for arm in $ARMS; do
        # The chain: piece i starts when piece i - 1 ends in any state; the test, when the last one ends (or is
        # cancelled by the piece that finished) and fails by itself if no release came out.
        local chain=() prev= dep i
        mkdir -p "$CKPTS/${START}_mp20bat_$arm"
        for i in $(seq 1 $PIECES); do
            dep=
            [ -n "$prev" ] && dep=--dependency=afterany:$prev
            [ -z "$prev" ] && [ "${arm#soft}" != "$arm" ] && [ -n "$modes_jobs" ] && dep=--dependency=afterok:$modes_jobs
            prev=$(sbatch $common $train_res --signal=B:USR1@600 $dep --job-name=${p}train_${arm}_$i "$SCRIPT" train $arm)
            chain+=("$prev")
        done
        echo "${chain[*]}" > "$CKPTS/${START}_mp20bat_$arm/chain_jobs"
        echo "train  $arm ${chain[*]}"
        submit_tests $arm "$CKPTS/${START}_mp20bat_$arm/release" $prev
    done
    submit_compare
}

# A test chain for one model: TEST_PIECES jobs, the first after <after> (a job id, or "" for none), each next one
# after the last ends in any state. Adds every id to deps, for compare.
submit_tests() {
    local name=$1 model=$2 after=$3 prev=$3 dep i chain=()
    mkdir -p "$RESULTS/$name"
    for i in $(seq 1 $TEST_PIECES); do
        dep=; [ -n "$prev" ] && dep=--dependency=afterany:$prev
        prev=$(sbatch $common $test_res $dep --job-name=${p}test_${name}_$i "$SCRIPT" test $name "$model")
        chain+=("$prev")
    done
    echo "${chain[*]}" > "$RESULTS/$name/chain_jobs"
    echo "test   $name ${chain[*]}"
    deps+=:$(IFS=:; echo "${chain[*]}")
}

# compare, once every test piece has ended (most are cancelled by the piece that finishes, which afterok never
# accepts); it fails by itself if a report is missing.
submit_compare() {
    job=$(sbatch --partition=standard --cpus-per-task=2 --mem=8G --time=00:30:00 $common --job-name=${p}compare \
        --dependency=afterany:${deps#:} "$SCRIPT" compare)
    echo "compare $job"
    echo "results: $RESULTS"
}

# Only the test chains and compare, for models whose training is already queued or done: each soft arm's chain waits
# for the last piece of its training chain (ckpts/<START>_mp20bat_<arm>/chain_jobs).
submit_tests_only() {
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
    mkdir -p "$RESULTS/logs"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err"
    local common="--account=$ACCOUNT --nodes=1 --ntasks=1 --no-requeue --parsable $logs"
    local test_res="--partition=gpu --constraint=a6000|a40 --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=$TEST_TIME"
    local job deps= p=mp20bat_${START}_ arm last
    [ "$START" = fm2 ] && submit_tests fm2 fm2 ""
    for arm in $ARMS; do
        last=$(awk '{print $NF}' "$CKPTS/${START}_mp20bat_$arm/chain_jobs" 2>/dev/null || true)
        submit_tests $arm "$CKPTS/${START}_mp20bat_$arm/release" "$last"
    done
    submit_compare
}


# ---------------------------------------------------------------- which stage this call runs
cd "$REPO"
case "${1:-submit}" in
    submit)  submit ;;
    tests)   submit_tests_only ;;
    modes)   : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
             HF_HUB_OFFLINE=0 "$PYTHON" examples/MaterialsSaddles/data_prep.py --subset mp20bat
             jobs=$(submit_modes); echo "soft modes: ${jobs:-every shard already done} -> $SOFT_MODES" ;;
    mode_shard) git log -1 --format="code: %h %s"; mode_shard "$2" "$3" "$4" ;;
    train)   git log -1 --format="code: %h %s"; git status --short -uno | sed 's/^/  uncommitted: /'; train "$2" ;;
    test)    git log -1 --format="code: %h %s"; test_model "$2" "$3" "${@:4}" ;;
    compare) compare ;;
esac
