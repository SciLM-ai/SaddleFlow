#!/bin/bash
# train_fm2.sh -- FM2's training run with this repository's code: FM1's released weights fine-tuned for one epoch on all four
# MaterialsSaddles subsets with mover-set starts and a per-atom flag. Run it on the first node of a Slurm allocation; it
# starts one rank per GPU with srun (SPMD, static rendezvous, as examples/MaterialsSaddles/run.sh). FM2 used 64 GH200 nodes
# with one GPU each and 8 records per GPU (global batch 512); any GPU count that divides 512 gives the same schedule.
#
# The same recipe runs on two other backbones, each a fine-tune that starts from FM2 by default (MODEL):
#     fm2                 FM2's run as it was: FM1's weights, the stock UMA-M backbone (the default)
#     fm_conv_separation  conv-layer separation (train.py --conv-layer-separation): every edge message keeps only its
#                         mirror-commuting part, so the model is mirror-equivariant; same weights, no new parameters.
#                         train_conv_separation.sh
#     fm_o3               the uma_o3 backbone with pseudo (mirror-odd) channels (train.py --pseudo-channels): FM2's
#                         weights in the ordinary channels, FM2's W2 routed through the hidden pseudo channels
#                         (PSEUDO_START conv_layer_separation, the default) or dropped (zero), the pseudo channels
#                         starting at zero.
#                         train_o3.sh
#
# usage:  OUT=<output dir> [PY=python] [GPUS_PER_NODE=1] [MODEL=fm2|fm_conv_separation|fm_o3] [INIT=<release dir>] \
#         [RESUME_FROM=<OUT>/gen/checkpoint_step_NNNNN] [MAX_STEPS=N] [EXTRA_ARGS="..."] bash examples/FM2/train_fm2.sh
#   INIT         the starting weights, a directory with config.json + model.safetensors; default FM1 for fm2 (FM1= is
#                still read), FM2 for the others, downloaded from Hugging Face (SciLM/SaddleFlow, gated: accept its
#                terms and log in)
#   MAX_STEPS    stop after N optimizer steps instead of one epoch (warmup, cosine horizon and EMA window follow it)
#   EXTRA_ARGS   more train.py arguments, appended last (a repeated option takes the last value)
#   fm_o3 only:  PSEUDO_CHANNELS (32), PSEUDO_HIDDEN_CHANNELS (128), PSEUDO_START (conv_layer_separation, which needs
#                PSEUDO_HIDDEN_CHANNELS=128 and the ordinary experts, so the start is FM2 with conv-layer separation |
#                zero, FM2 without W2), PSEUDO_NUM_EXPERTS (unset: the ordinary weights' 32 experts; 0 one shared
#                weight; K their own K experts and router; needs PSEUDO_START=zero). 64/64 from zero is the Al pseudo64
#                arm and 16/128 from conv_layer_separation the Al pseudo16_from_separation arm.
# Data: the MaterialsSaddles v2 release under $MATERIALSSADDLES_ROOT (examples/MaterialsSaddles/data_prep.py).
# Export a checkpoint for SaddleFlow.from_pretrained with examples/MaterialsSaddles/export_pretrained.py.
set -euo pipefail
: "${OUT:?set OUT to the output directory}" "${MATERIALSSADDLES_ROOT:?set MATERIALSSADDLES_ROOT to the v2 data}"
PY=${PY:-python}; GPUS_PER_NODE=${GPUS_PER_NODE:-1}; MODEL=${MODEL:-fm2}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,); NN=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)
WORLD=$(( NN * GPUS_PER_NODE ))
(( 512 % WORLD == 0 )) || { echo "the GPU count ($WORLD) must divide the global batch 512"; exit 1; }
BS=$(( 512 / WORLD ))
FM1_REVISION=f003c2699ac1b9eb0446fa128f9f34c249af9757   # SciLM/SaddleFlow main: FM1
FM2_REVISION=1d364ab8fc4de2d1d302ca892297df6567d3d90e   # SciLM/SaddleFlow fm2: FM2
case "$MODEL" in
  fm2)                MODEL_ARGS=""; INIT=${INIT:-${FM1:-}}; REVISION=$FM1_REVISION ;;
  fm_conv_separation) MODEL_ARGS="--conv-layer-separation"; REVISION=$FM2_REVISION ;;
  fm_o3)              MODEL_ARGS="--pseudo-channels ${PSEUDO_CHANNELS:-32} --pseudo-hidden-channels ${PSEUDO_HIDDEN_CHANNELS:-128}"
                      MODEL_ARGS+=" --pseudo-start ${PSEUDO_START:-conv_layer_separation}"
                      if [ -n "${PSEUDO_NUM_EXPERTS:-}" ]; then MODEL_ARGS+=" --pseudo-num-experts $PSEUDO_NUM_EXPERTS"; fi
                      REVISION=$FM2_REVISION ;;
  *) echo "MODEL must be fm2, fm_conv_separation or fm_o3, not $MODEL"; exit 1 ;;
esac
if [ -n "${MAX_STEPS:-}" ]; then
  STEPS=$MAX_STEPS; MODEL_ARGS+=" --max-steps $MAX_STEPS"
else
  STEPS=132226                                  # one epoch of 67.7 M records at batch 512 (sets the EMA window)
fi
EMA=$($PY -c "print(max(0.0, 1 - 50 / $STEPS))")   # 0.9996218595435088 for one epoch, the EMA decay FM2 used
mkdir -p "$OUT"
if [ -z "${INIT:-}" ] && { [ -z "${RESUME_FROM:-}" ] || [ "$MODEL" = fm_o3 ]; }; then
  INIT=$($PY -c "from huggingface_hub import snapshot_download as d; print(d('SciLM/SaddleFlow', revision='$REVISION', allow_patterns=['config.json', 'model.safetensors']))")
fi
if [ -n "${RESUME_FROM:-}" ]; then
  START="--resume-from $RESUME_FROM"            # the checkpoint holds weights, optimizer, schedule and EMA
  # fm_o3 builds its backbone from the starting release's settings, so it needs INIT also when resuming (the weights
  # come from the checkpoint)
  if [ "$MODEL" = fm_o3 ]; then START+=" --init-weights $INIT"; fi
else
  START="--init-weights $INIT"
fi
# The settings FM2 ran with, resolved: launch_full_slot_d.sh's base command overridden by start_ft.sh 19 (provenance/).
ARGS="--all-subsets --subset-repeat oc22=8,mp20bat=8,oc20=2 --task-name-map oc22=oc20 --com-symmetric-loss \
  --output-dir $OUT/gen --backbone uma-m-1p1 --mixed-precision no --grad-clip-norm 1.0 --batch-size $BS --num-epochs 1 \
  --learning-rate 1e-3 --uma-lr 3e-3 --warmup-steps $(( 250 * WORLD )) --ema-decay $EMA --loss-type huber --huber-delta 0.05 \
  --delta-endpoint-channels 0 --no-inject-force --no-dimer-residual --no-frozen-force-backbone --no-endpoint-features \
  --eigenmode-aux-weight 0 --unfreeze-uma-all --early-time-film-blocks 0,1,2,3,4,5,6,7,8,9 --head-depth 3 --attn-layers 0 \
  --xt-target-correction --xt-perturb-sigma 0.05 \
  --mover-start-prob 1 --mover-thresh 0.5 --mover-sigma 0.3 --mover-u0-prob 0.5 --inject-flag \
  --mover-all-prob 0.2 --mover-thresh-max 1.0 --mover-ball-prob 0.2 --mover-ball-rmin 3 --mover-ball-rmax 5 --align-com \
  --log-every 50 --save-every-steps 2000 --val-every-steps 2000 --max-val-records 4000 --num-workers 4 \
  $MODEL_ARGS $START ${EXTRA_ARGS:-}"
echo "[$MODEL] $NN nodes x $GPUS_PER_NODE GPUs, $BS records per GPU, EMA $EMA, from ${RESUME_FROM:-$INIT} -> $OUT  $(date)"
srun --nodelist="$NODES" --nodes=$NN --ntasks=$WORLD --ntasks-per-node=$GPUS_PER_NODE --unbuffered bash -c "
  export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 MATERIALSSADDLES_ROOT=$MATERIALSSADDLES_ROOT
  export MASTER_ADDR=${NODES%%,*} MASTER_PORT=${MASTER_PORT:-29511} RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
  exec $PY -u $REPO/examples/MaterialsSaddles/train.py $ARGS" > "$OUT/gen.log" 2>&1
echo "[$MODEL] done $(date)"
