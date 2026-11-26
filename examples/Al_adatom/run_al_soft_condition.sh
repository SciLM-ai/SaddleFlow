#!/bin/bash
# FM2 fine-tuned on the Al(100) + adatom triplets with the soft-mode condition (saddleflow/flow/soft_modes.py), with and
# without conv-layer separation: FM2 + flags + the condition, against the FM2 + flags fine-tunes of
# run_al_conv_layer_separation.sh (same recipe, epochs and seed). Rivanna paths. Only the reactant has modes: its records
# train with their start -> saddle displacement projected onto the K softest local modes (the mobile atoms within RADIUS
# of the saddle's most-moving atom, a block of the reactant's Hessian; RADIUS empty: global modes), every product record
# with the zero condition.
#
#     modes   soft_modes.py: the reactant's Hessian (UMA-S-1.2 oc20, 772 force calls) and the table for choosing K
#     train   ARM=<arm>: train.py with the condition; arms soft (stock) and soft_conv_layer_separation
#     sample  ARM=<arm> COND=<random|off> SMODE=<movers|ball>: sample.py with the baselines' seed and draws; random
#             conditions (soft-weighted combinations of the K softest local modes), or the zero condition as a control
#     compare score.py on the new models and the FM2 + flags fine-tunes (plain, conv_layer_separation)
#
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_soft_condition.sh          # modes (if missing), then both arms
#     ACCOUNT=<allocation> AFTER="<arm>:<train job> ..." bash ... sample_submit      # sample once each arm has trained
#
# Where everything goes (DATA=/scratch/gqs7zr/saddleflow):
#     $DATA/results/al_soft_condition/soft_modes/reactant.npz
#     $DATA/ckpts/al_fm2_ft_<arm>_k<K>[_r<RADIUS>]/release   each fine-tune (checkpoint_final is ~22 GB)
#     $DATA/results/al_soft_condition/logs/
set -euo pipefail

K=${K:-4}
RADIUS=${RADIUS-5}
TILT=${TILT:-0}
DROP=${DROP:-0.2}
EPOCHS=20               # as the plain and conv_layer_separation fine-tunes
BATCH=8
TRAIN_SEED=42
MODES_GPU=a6000         # UMA-S forces on one structure: any GPU
TRAIN_GPU=rtxpro6000    # ~50 GB peak at batch 8: 80 GB A100, RTX Pro 6000 or B200
MODES_TIME=00:30:00
TRAIN_TIME=01:45:00     # b200: 33-40 min; the RTX Pro 6000 is slower (not measured on Al)
ARMS="soft soft_conv_layer_separation"
N_MOVERS=10             # as run_al_conv_layer_separation.sh
N_BALL=2000
SAMPLE_SEED=0
SAMPLE_GPU="a6000|a40|rtxpro6000|a100_80gb|b200"   # inference fits on any of them
SAMPLE_TIME=08:00:00    # b200: movers ~1.5 h, ball ~1 h for the baselines
SAMPLES="random:movers random:ball off:ball"

REPO=/sfs/gpfs/tardis/home/gqs7zr/ai4mat/SaddleFlow
PYTHON=/home/gqs7zr/.conda/envs/saddleflow/bin/python
SCRIPT=$REPO/examples/Al_adatom/run_al_soft_condition.sh
DATA=/scratch/gqs7zr/saddleflow
CACHE=/scratch/gqs7zr/cache
FM2=$CACHE/huggingface/hub/models--SciLM--SaddleFlow/snapshots/1d364ab8fc4de2d1d302ca892297df6567d3d90e
RESULTS=$DATA/results/al_soft_condition
BASELINES=$DATA/results/al_conv_layer_separation    # FM2 + flags fine-tunes, sampled with the same seed
MODES=$RESULTS/soft_modes/reactant.npz

export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=/tmp
export HF_HOME=$CACHE/huggingface
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token

ckpt() { echo "$DATA/ckpts/al_fm2_ft_$1_k$K${RADIUS:+_r$RADIUS}"; }

train_arm() {
    local args=(--init "$FM2" --num-epochs $EPOCHS --batch-size $BATCH --seed $TRAIN_SEED --soft-modes "$MODES"
                --soft-condition-k $K --soft-condition-tilt $TILT --soft-condition-drop-prob $DROP)
    [ -n "$RADIUS" ] && args+=(--soft-condition-radius "$RADIUS")
    case "$1" in
        soft) ;;
        soft_conv_layer_separation) args+=(--conv-layer-separation) ;;
        *) echo "unknown arm $1" >&2; exit 1 ;;
    esac
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    "$PYTHON" -u examples/Al_adatom/train.py "${args[@]}" --output-dir "$(ckpt "$1")"
    grep -q '"soft_condition"' "$(ckpt "$1")/release/config.json" || { echo "release has no soft_condition" >&2; exit 1; }
}

submit() {
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
    mkdir -p "$RESULTS/logs"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err" common mj tj
    common="--account=$ACCOUNT --partition=gpu --nodes=1 --ntasks=1 --no-requeue --parsable $logs --gres=gpu:1"
    local dep=""
    if [ ! -f "$MODES" ]; then
        mj=$(sbatch $common --constraint=$MODES_GPU --cpus-per-task=8 --mem=64G --time=$MODES_TIME \
            --job-name=al_soft_modes "$SCRIPT" modes)
        echo "modes $mj"; dep="--dependency=afterok:$mj"
    fi
    for arm in $ARMS; do
        tj=$(sbatch $common --constraint=$TRAIN_GPU --cpus-per-task=8 --mem=96G --time=$TRAIN_TIME \
            --job-name=al_train_${arm}_k$K${RADIUS:+_r$RADIUS} $dep \
            --export=ALL,ARM=$arm,K=$K,RADIUS=$RADIUS,TILT=$TILT,DROP=$DROP \
            "$SCRIPT" train)
        echo "$arm: train $tj -> $(ckpt "$arm")"
    done
}

sample_run() {
    local model n; model="$(ckpt "$1")/release"
    [ "$3" = movers ] && n=$N_MOVERS || n=$N_BALL
    nvidia-smi --query-gpu=name --format=csv,noheader
    "$PYTHON" -u examples/Al_adatom/sample.py --model "$model" --mode "$3" --n $n --seed $SAMPLE_SEED \
        --soft-condition "$2" --out "$RESULTS/$1/$2/$3"
}

compare() {
    {
        echo "Al(100) + adatom: FM2 + flags fine-tunes (plain, conv_layer_separation) against FM2 + flags + local soft"
        echo "modes (k $K, r ${RADIUS:-global} A); conditions random, or off (zero). sample.py seed $SAMPLE_SEED; score.py, 0.2 A."
        for m in movers ball; do
            echo
            local dirs=("$BASELINES/plain/$m" "$BASELINES/conv_layer_separation/$m")
            for arm in $ARMS; do for c in random off; do
                [ -f "$RESULTS/$arm/$c/$m/endpoints.traj" ] && dirs+=("$RESULTS/$arm/$c/$m")
            done; done
            "$PYTHON" examples/Al_adatom/score.py "${dirs[@]}"
        done
    } > "$RESULTS/compare.txt"
    cat "$RESULTS/compare.txt"
}

sample_submit() {
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}" "${AFTER:?Pass AFTER=<arm>:<train job> ...}"
    local logs="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err" common pair arm tj sj ids=()
    common="--account=$ACCOUNT --partition=gpu --nodes=1 --ntasks=1 --no-requeue --parsable $logs --gres=gpu:1"
    for pair in $AFTER; do
        arm=${pair%%:*}; tj=${pair#*:}
        for s in $SAMPLES; do
            sj=$(sbatch $common --constraint="$SAMPLE_GPU" --cpus-per-task=8 --mem=64G --time=$SAMPLE_TIME \
                --job-name=al_sample_${arm}_${s%%:*}_${s#*:} --dependency=afterok:$tj \
                --export=ALL,ARM=$arm,COND=${s%%:*},SMODE=${s#*:},K=$K,RADIUS=$RADIUS "$SCRIPT" sample)
            ids+=($sj); echo "$arm ${s%%:*} ${s#*:}: sample $sj (after $tj)"
        done
    done
    echo "compare $(sbatch --account=$ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=32G \
        --time=00:30:00 --no-requeue --parsable $logs --job-name=al_soft_compare \
        --dependency=afterany:$(IFS=:; echo "${ids[*]}") --export=ALL,K=$K,RADIUS=$RADIUS "$SCRIPT" compare)"
}

cd "$REPO"
provenance() { git log -1 --format="code: %h %s"; git status --short -uno | sed 's/^/  uncommitted: /'; }
case "${1:-submit}" in
    submit) submit ;;
    modes)  provenance; nvidia-smi --query-gpu=name --format=csv,noheader
            "$PYTHON" -u examples/Al_adatom/soft_modes.py --out "$MODES" ;;
    train)  provenance; : "${ARM:?}"; train_arm "$ARM" ;;
    sample) provenance; : "${ARM:?}" "${COND:?}" "${SMODE:?}"; sample_run "$ARM" "$COND" "$SMODE" ;;
    compare) compare ;;
    sample_submit) sample_submit ;;
esac
