#!/bin/bash
# FM2 fine-tuned on the Al(100) + adatom triplets on the CS cluster, one uma_o3 arm and training seed per chain, then
# sampled and scored against the earlier models (fm2, plain, conv_layer_separation and their seed-43 repeats, trained on
# Rivanna; pseudo16_from_separation, trained here). Same settings as run_al_conv_layer_separation.sh (20 epochs, batch
# 8, all 353 triplets, sample.py seed 0, score.py at 0.2 A).
#
# The arms (ARM):
#     pseudo16_from_separation  16 pseudo channels, 128 pseudo hidden, started at FM2 with conv-layer separation
#     pseudo<Cp>_zero           Cp pseudo channels (Cp <= 128; 32 by default), 128 pseudo hidden, every parity switch on
#                               (pseudo gate, paired l = 0 activation and norm, stock-form FiLM, parity head), pseudo
#                               weights started at zero (FM2 with W2 dropped; the writers into the pseudo channels zero,
#                               the readers random)
#     pseudo<Cp>_symmetrised    the same model started at the mirror-averaged FM2, truncated to Cp pseudo channels (the
#                               odd parts of channels Cp..127 dropped after every layer)
# The step-0 check (examples/MaterialsSaddles/check_starts.py) found no plateau in how much of the mirror-averaged FM2 the truncated
# start keeps (Cp 32/48/64/96: 24/31/44/70 %), so Cp is chosen by cost: 32 (1.96 B trainable; 64: 2.31 B).
#
# What runs (each stage of a chain waits for the one before):
#     memcheck  ARM=<arm>: train.py for MEMCHECK_STEPS steps in benchmark mode (no checkpoint): step time and peak
#               GPU memory. Run memcheck-submit before the first full run of a new arm.
#     train     ARM=<arm> TRAIN_SEED=<seed>: train.py, then check the release's config
#     sample    the same: sample.py movers and ball, SAMPLE_SEED for every model (the same noise draws)
#     score     score.py on the reference models and every run here with both samples -> $RESULTS/compare.txt
#
# Jobs run from a worktree pinned at the commit to run (REPO), so branch switches in the main checkout cannot reach
# queued jobs:
#     git worktree add --detach /u/gqs7zr/SaddleFlow-<commit> <commit>
#     REPO=/u/gqs7zr/SaddleFlow-<commit> bash examples/Al_adatom/run_al_cs.sh memcheck-submit
#     REPO=/u/gqs7zr/SaddleFlow-<commit> bash examples/Al_adatom/run_al_cs.sh submit        # ARMS x SEEDS chains
#     REPO=... ARMS="pseudo32_symmetrised" SEEDS="43" bash examples/Al_adatom/run_al_cs.sh submit
#
# Where everything goes (DATA=/bigtemp/gqs7zr/saddleflow):
#     $DATA/experiments/al_<arm>[_seed<N>]/ckpt/release          the fine-tune (checkpoint_final: ~30 GB for pseudo32)
#     $DATA/experiments/al_<arm>[_seed<N>]/samples/{movers,ball}/endpoints.traj
#     $DATA/experiments/al_<arm>[_seed<N>]/logs/
#     $DATA/results/al_cs/compare.txt, memcheck/
set -euo pipefail

# ---------------------------------------------------------------- the experiment's settings
EPOCHS=20
BATCH=8
TRAIN_SEED=${TRAIN_SEED:-42}
N_MOVERS=10
N_BALL=2000
SAMPLE_SEED=0
MEMCHECK_STEPS=10
MEMCHECK_WARMUP=3
ARMS=${ARMS:-"pseudo32_zero pseudo32_symmetrised"}     # submit: these arms ...
SEEDS=${SEEDS:-"42 43"}                                  # ... with these training seeds
TRAIN_GPUS=${TRAIN_GPUS:-"h100_94gb|a100_80gb"}  # pseudo16 (1.76 B): ~50 GB peak; pseudo32 (1.96 B)
                                                 # needs ~39 GB for weights, gradients, Adam state and EMA alone
SAMPLE_GPUS=${SAMPLE_GPUS:-$TRAIN_GPUS}          # inference only; smaller cards untested
TRAIN_TIME=${TRAIN_TIME:-06:00:00}               # pseudo16 on A100-80GB: 2 h 20 min; pseudo32 ~1.1x the compute
SAMPLE_TIME=${SAMPLE_TIME:-12:00:00}             # pseudo16 on A100-80GB: 5 h 25 min

# ---------------------------------------------------------------- where things are
REPO=${REPO:-}
PYTHON=/u/gqs7zr/.conda/envs/saddleflow/bin/python
DATA=/bigtemp/gqs7zr/saddleflow
CACHE=/bigtemp/gqs7zr/cache
FM2=$CACHE/huggingface/hub/models--SciLM--SaddleFlow/snapshots/1d364ab8fc4de2d1d302ca892297df6567d3d90e
RIVANNA=$DATA/results/al_conv_layer_separation   # fm2, plain, conv_layer_separation (+ _seed43), pseudo64 (64/64, no switches): Rivanna
RESULTS=$DATA/results/al_cs

export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export HF_HOME=$CACHE/huggingface HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
export XDG_CACHE_HOME=$CACHE/xdg FAIRCHEM_CACHE_DIR=$CACHE/fairchem

seed_tag() { [ "$1" = 42 ] && echo "" || echo "_seed$1"; }
exp_dir() { echo "$DATA/experiments/al_$1$(seed_tag "$2")"; }     # arm, seed

SWITCHES=(--pseudo-hidden-channels 128 --pseudo-gate parity --pseudo-scalar-act pair --pseudo-norm pair
          --pseudo-film-l0 none --head-pseudo)
arm_cp() { local cp=${1#pseudo}; echo "${cp%%_*}"; }     # pseudo32_zero -> 32
arm_args() {    # arm -> ARGS
    ARGS=(--init "$FM2" --num-epochs $EPOCHS --batch-size $BATCH --seed $TRAIN_SEED)
    case "$1" in
        pseudo16_from_separation)
            ARGS+=(--pseudo-channels 16 --pseudo-hidden-channels 128 --pseudo-start conv_layer_separation) ;;
        pseudo[0-9]*_zero|pseudo[0-9]*_symmetrised)
            ARGS+=(--pseudo-channels "$(arm_cp "$1")" "${SWITCHES[@]}" --pseudo-start "${1#*_}") ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
}

release_has() { grep -q "$2" "$1/config.json" || { echo "$1/config.json has no $2" >&2; exit 1; }; }
check_release() {   # arm, release directory
    release_has "$2" '"conv_layer_separation": false'
    case "$1" in
        pseudo16_from_separation)
            release_has "$2" '"pseudo_channels": 16'; release_has "$2" '"pseudo_hidden_channels": 128'
            release_has "$2" '"pseudo_start": "conv_layer_separation"' ;;
        pseudo[0-9]*_zero|pseudo[0-9]*_symmetrised)
            release_has "$2" "\"pseudo_channels\": $(arm_cp "$1")"; release_has "$2" '"pseudo_hidden_channels": 128'
            release_has "$2" "\"pseudo_start\": \"${1#*_}\""
            release_has "$2" '"pseudo_gate": "parity"'; release_has "$2" '"pseudo_scalar_act": "pair"'
            release_has "$2" '"pseudo_norm": "pair"'; release_has "$2" '"pseudo_film_l0": "none"'
            release_has "$2" '"head_pseudo": true' ;;
    esac
}


# ---------------------------------------------------------------- memcheck, train, sample, score
memcheck() {
    local out=$RESULTS/memcheck/${SLURM_JOB_ID}_$1
    mkdir -p "$out"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 2 > "$out/nvidia_smi.txt" &
    local smi=$!
    arm_args "$1"
    "$PYTHON" -u examples/Al_adatom/train.py "${ARGS[@]}" --output-dir "$out/run" --log-every 1 \
        --max-steps $MEMCHECK_STEPS --bench-warmup-steps $MEMCHECK_WARMUP --bench-output "$out/bench.json"
    kill $smi
    rm -rf "$out/run"
    echo "$1: peak GPU memory (nvidia-smi) $(sort -n "$out/nvidia_smi.txt" | tail -1) MiB"
    cat "$out/bench.json"
}

train_arm() {
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    arm_args "$1"
    local ckpt; ckpt=$(exp_dir "$1" "$TRAIN_SEED")/ckpt
    "$PYTHON" -u examples/Al_adatom/train.py "${ARGS[@]}" --output-dir "$ckpt"
    check_release "$1" "$ckpt/release"
}

sample_arm() {
    nvidia-smi --query-gpu=name --format=csv,noheader
    local exp; exp=$(exp_dir "$1" "$TRAIN_SEED")
    check_release "$1" "$exp/ckpt/release"
    for mode in movers ball; do
        local n=$N_MOVERS; [ $mode = ball ] && n=$N_BALL
        "$PYTHON" -u examples/Al_adatom/sample.py --model "$exp/ckpt/release" --mode $mode --n $n --seed $SAMPLE_SEED \
            --out "$exp/samples/$mode"
    done
}

score() {   # every model with both samples, the reference ones first
    local runs=() d
    for d in "$RIVANNA"/{fm2,plain,plain_seed43,conv_layer_separation,conv_layer_separation_seed43,pseudo64} \
             "$DATA"/experiments/al_pseudo*/samples; do
        [ -s "$d/movers/endpoints.traj" ] && [ -s "$d/ball/endpoints.traj" ] && runs+=("$d")
    done
    mkdir -p "$RESULTS"
    {
        echo "Al(100) + adatom: FM2 and its fine-tunes on all 353 triplets (fm2, plain, conv_layer_separation and their"
        echo "seed-43 repeats on Rivanna; the uma_o3 arms on the CS cluster)."
        echo "sample.py seed $SAMPLE_SEED: movers $N_MOVERS draws per saddle, ball $N_BALL draws; score.py, 0.2 A."
        echo
        "$PYTHON" examples/Al_adatom/score.py $(for r in "${runs[@]}"; do echo "$r/movers"; done)
        echo
        "$PYTHON" examples/Al_adatom/score.py $(for r in "${runs[@]}"; do echo "$r/ball"; done)
    } > "$RESULTS/compare.txt"
    cat "$RESULTS/compare.txt"
}


# ---------------------------------------------------------------- submit
need_repo() {
    [ -n "$REPO" ] && [ -d "$REPO/.git" -o -f "$REPO/.git" ] || {
        echo "set REPO to a worktree pinned at the commit to run (see the header)" >&2; exit 1; }
    git -C "$REPO" diff --quiet HEAD || { echo "$REPO has uncommitted changes" >&2; exit 1; }
    SCRIPT=$REPO/examples/Al_adatom/run_al_cs.sh
    [ -f "$SCRIPT" ] || { echo "$SCRIPT does not exist at $(git -C "$REPO" log -1 --format=%h)" >&2; exit 1; }
}

memcheck_submit() {
    need_repo
    mkdir -p "$RESULTS/memcheck"
    local arm
    for arm in $ARMS; do
        echo "$arm: memcheck $(sbatch --nodes=1 --ntasks=1 --no-requeue --parsable --partition=gpu \
            --constraint="$TRAIN_GPUS" --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=00:20:00 \
            --job-name=al_memcheck_$arm --output="$RESULTS/memcheck/%x_%j.out" \
            --export=ALL,REPO=$REPO,ARM=$arm "$SCRIPT" memcheck)"
    done
}

submit() {
    need_repo
    local arm seed exp tj sj cj samples=()
    for arm in $ARMS; do
        for seed in $SEEDS; do
            exp=$(exp_dir "$arm" "$seed")
            [ ! -e "$exp/ckpt/release" ] || { echo "$exp/ckpt/release exists; move it before rerunning" >&2; exit 1; }
            mkdir -p "$exp/logs"
            local common="--nodes=1 --ntasks=1 --no-requeue --parsable --output=$exp/logs/%x_%j.out
                          --export=ALL,REPO=$REPO,ARM=$arm,TRAIN_SEED=$seed"
            local gpu="--partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=96G"
            tj=$(sbatch $common $gpu --constraint="$TRAIN_GPUS" --time=$TRAIN_TIME \
                --job-name=al_train_$arm$(seed_tag "$seed") "$SCRIPT" train)
            sj=$(sbatch $common $gpu --constraint="$SAMPLE_GPUS" --time=$SAMPLE_TIME \
                --job-name=al_sample_$arm$(seed_tag "$seed") --dependency=afterok:$tj "$SCRIPT" sample)
            samples+=("$sj")
            echo "$arm seed $seed: train $tj   sample $sj   -> $exp"
        done
    done
    mkdir -p "$RESULTS/logs"
    cj=$(sbatch --nodes=1 --ntasks=1 --no-requeue --parsable --partition=cpu --cpus-per-task=2 --mem=8G \
        --time=00:30:00 --job-name=al_score_cs --output="$RESULTS/logs/%x_%j.out" --export=ALL,REPO=$REPO \
        --dependency=afterany:$(IFS=:; echo "${samples[*]}") "$SCRIPT" score)
    echo "score $cj (after every sample job) -> $RESULTS/compare.txt"
}


# ---------------------------------------------------------------- which stage this call runs
provenance() { git -C "$REPO" log -1 --format="code: %h %s"; git -C "$REPO" status --short -uno | sed 's/^/  uncommitted: /'; }
case "${1:-submit}" in
    memcheck-submit) memcheck_submit ;;
    submit)          submit ;;
    memcheck)        cd "$REPO"; provenance; : "${ARM:?}"; memcheck "$ARM" ;;
    train)           cd "$REPO"; provenance; : "${ARM:?}"; train_arm "$ARM" ;;
    sample)          cd "$REPO"; provenance; : "${ARM:?}"; sample_arm "$ARM" ;;
    score)           cd "$REPO"; provenance; score ;;
    *) echo "usage: $0 [memcheck-submit|submit|memcheck|train|sample|score]" >&2; exit 1 ;;
esac
