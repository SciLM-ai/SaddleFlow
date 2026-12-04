#!/bin/bash
# train_fm1.sh -- FM1's training run with this repository's code: UMA-M-1.1 trained for one epoch on all four MaterialsSaddles
# subsets with path starts (the model of the MaterialsSaddles paper). Run it on the first node of a Slurm allocation; it
# starts one rank per GPU with srun (SPMD, static rendezvous). FM1 used 64 GH200 nodes with one GPU each and 8 records per
# GPU (global batch 512); any GPU count that divides 512 gives the same schedule.
#
# The same recipe from base UMA-M on three mirror-equivariant backbones (MODEL); each start applies to the backbone, and
# the time-FiLM and velocity head start fresh as in FM1:
#     fm1                 FM1's run as it was: the stock UMA-M backbone (the default)
#     fm_conv_separation  conv-layer separation (train.py --conv-layer-separation): every edge message keeps only its
#                         mirror-commuting part; UMA-M's weights, no new parameters
#     fm_o3               linear-only uma_o3 (train.py --pseudo-channels): 32 pseudo channels, 128 pseudo hidden, started
#                         at UMA-M with conv-layer separation (UMA-M's W2 routed through the hidden pseudo channels, the
#                         per-atom pseudo channels at zero)
#     fm_o3_adv           full uma_o3: fm_o3 plus the parity nonlinearities (pseudo gate, paired l = 0 activation and
#                         norm, stock-form FiLM) and the parity head, started at the mirror-averaged UMA-M backbone
#                         truncated to 32 pseudo channels (--pseudo-start symmetrised)
#   PSEUDO_CHANNELS (32) and PSEUDO_HIDDEN_CHANNELS (128; both starts need 128) set the uma_o3 widths.
# examples/MaterialsSaddles/check_starts.py --stock uma-m-1p1 checks the starts on UMA-M (CPU).
#
# usage:  OUT=<output dir> [PY=python] [GPUS_PER_NODE=1] [MODEL=fm1|fm_conv_separation|fm_o3|fm_o3_adv] \
#         [RESUME_FROM=<OUT>/checkpoint_step_NNNNN] bash examples/FM1/train_fm1.sh
# Data: the MaterialsSaddles v2 release under $MATERIALSSADDLES_ROOT (examples/MaterialsSaddles/data_prep.py). UMA-M-1.1 is
# fetched by fairchem (gated on Hugging Face: accept facebook/UMA's terms and log in).
set -euo pipefail
: "${OUT:?set OUT to the output directory}" "${MATERIALSSADDLES_ROOT:?set MATERIALSSADDLES_ROOT to the v2 data}"
PY=${PY:-python}; GPUS_PER_NODE=${GPUS_PER_NODE:-1}; MODEL=${MODEL:-fm1}
O3="--pseudo-channels ${PSEUDO_CHANNELS:-32} --pseudo-hidden-channels ${PSEUDO_HIDDEN_CHANNELS:-128}"
case "$MODEL" in
  fm1)                MODEL_ARGS="" ;;
  fm_conv_separation) MODEL_ARGS="--conv-layer-separation" ;;
  fm_o3)              MODEL_ARGS="$O3 --pseudo-start conv_layer_separation" ;;
  fm_o3_adv)          MODEL_ARGS="$O3 --pseudo-start symmetrised --pseudo-gate parity --pseudo-scalar-act pair"
                      MODEL_ARGS+=" --pseudo-norm pair --pseudo-film-l0 none --head-pseudo" ;;
  *) echo "MODEL must be fm1, fm_conv_separation, fm_o3 or fm_o3_adv, not $MODEL"; exit 1 ;;
esac
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | paste -sd,); NN=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)
WORLD=$(( NN * GPUS_PER_NODE ))
(( 512 % WORLD == 0 )) || { echo "the GPU count ($WORLD) must divide the global batch 512"; exit 1; }
BS=$(( 512 / WORLD ))
mkdir -p "$OUT"
START=""; [ -n "${RESUME_FROM:-}" ] && START="--resume-from $RESUME_FROM"   # resumes mid-epoch, skipping trained batches
# The settings FM1 ran with (provenance/scripts/launch_foundation.sh), with the per-GPU batch and warmup scaled to the GPU count.
ARGS="--all-subsets --output-dir $OUT --subset-repeat oc22=8,mp20bat=8,oc20=2 --task-name-map oc22=oc20 \
  --backbone uma-m-1p1 --mixed-precision no --grad-clip-norm 1.0 --batch-size $BS --num-epochs 1 \
  --learning-rate 1e-3 --uma-lr 3e-3 --warmup-steps $(( 250 * WORLD )) --ema-decay 0.9996 \
  --loss-type huber --huber-delta 0.05 \
  --delta-endpoint-channels 0 --path-start-prob 1.0 --path-noise-sigma 0.3 --path-u-power 2.0 \
  --log-every 50 --save-every-epochs 1 --save-every-steps 2000 --val-every-steps 2000 --max-val-records 4000 \
  --num-workers 2 --unfreeze-uma-all --early-time-film-blocks 0,1,2,3,4,5,6,7,8,9 --head-depth 3 --attn-layers 0 \
  --com-symmetric-loss --xt-target-correction --xt-perturb-sigma 0.05 \
  --no-inject-force --no-dimer-residual --no-frozen-force-backbone --no-endpoint-features --eigenmode-aux-weight 0 \
  $MODEL_ARGS $START"
echo "[$MODEL] $NN nodes x $GPUS_PER_NODE GPUs, $BS records per GPU -> $OUT  $(date)"
srun --nodelist="$NODES" --nodes=$NN --ntasks=$WORLD --ntasks-per-node=$GPUS_PER_NODE --unbuffered bash -c "
  export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 MATERIALSSADDLES_ROOT=$MATERIALSSADDLES_ROOT
  export MASTER_ADDR=${NODES%%,*} MASTER_PORT=${MASTER_PORT:-29521} RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
  exec $PY -u $REPO/examples/MaterialsSaddles/train.py $ARGS" > "$OUT/train.log" 2>&1
echo "[$MODEL] done $(date)"
