#!/bin/bash
#SBATCH -J uma_o3_symmetrised
#SBATCH -N 64
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH -t 48:00:00
#SBATCH -o %x_%j.out
#SBATCH --no-requeue
# train_uma_o3_symmetrised.sh -- full uma_o3: the w2_routed model plus the parity nonlinearities (pseudoscalar gate,
# paired l = 0 activation and norm, stock-form FiLM on pseudo l = 0) and the parity head (about 2.0 B parameters). Start
# symmetrised: the mirror-averaged UMA-M backbone, its odd part truncated to 32 pseudo channels (on UMA-M it closes 29 %
# of the gap between conv-layer separation and the full mirror average; 128 channels would close all of it).
#
# A full fine-tune of base UMA-M-1.1, as FM1 started (examples/FM1), under FM2's training conditions (examples/FM2):
# noise on a chosen set of atoms (mover-set starts), the per-atom flag that marks them (--inject-flag) and the rigid
# drift removed in bulk systems (--align-com). One epoch over all four MaterialsSaddles subsets, global batch 512. The
# start applies to the backbone; the time-FiLM, the flag layers and the velocity head start fresh. One rank per GPU
# (SPMD); any GPU count that divides 512 gives the same schedule, but never resume on a different count. FM2's stock
# model took about 63 h on 64 GH200s, so expect two or more allocations.
#
# Submit from the repository root (add your cluster's -A <account>, -p <partition> or -C <constraint>):
#     sbatch --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data> examples/o3/train_uma_o3_symmetrised.sh
# Resume after the time limit (same GPU count):
#     sbatch --export=ALL,OUT=<output dir>,MATERIALSSADDLES_ROOT=<v2 data>,RESUME_FROM=<output dir>/checkpoint_step_NNNNNNNN \
#         examples/o3/train_uma_o3_symmetrised.sh
# Optional: PY (python), MASTER_PORT (29521).
set -euo pipefail
: "${OUT:?set OUT to the output directory}" "${MATERIALSSADDLES_ROOT:?set MATERIALSSADDLES_ROOT to the v2 data}"
REPO=${SLURM_SUBMIT_DIR:-$PWD}
[ -f "$REPO/examples/MaterialsSaddles/train.py" ] || { echo "submit from the SaddleFlow repository root"; exit 1; }
PY=${PY:-python}
WORLD=$SLURM_NTASKS
(( 512 % WORLD == 0 )) || { echo "the GPU count ($WORLD) must divide the global batch 512"; exit 1; }
BS=$(( 512 / WORLD ))

# ------------------------------------------------------------------------------------------------- the model
MODEL_ARGS="--pseudo-channels 32 --pseudo-hidden-channels 128 --pseudo-start symmetrised --pseudo-gate parity"
MODEL_ARGS+=" --pseudo-scalar-act pair --pseudo-norm pair --pseudo-film-l0 none --head-pseudo"

# FM2's settings (examples/FM2/train_fm2.sh) without --init-weights, so the start is base UMA-M; EMA decay 1 - 50 / 132,226
# (the steps of one epoch), as FM2.
ARGS="--all-subsets --subset-repeat oc22=8,mp20bat=8,oc20=2 --task-name-map oc22=oc20 --com-symmetric-loss \
  --output-dir $OUT --backbone uma-m-1p1 --mixed-precision no --grad-clip-norm 1.0 --batch-size $BS --num-epochs 1 \
  --learning-rate 1e-3 --uma-lr 3e-3 --warmup-steps $(( 250 * WORLD )) --ema-decay 0.9996218595435088 \
  --loss-type huber --huber-delta 0.05 \
  --delta-endpoint-channels 0 --no-inject-force --no-dimer-residual --no-frozen-force-backbone --no-endpoint-features \
  --eigenmode-aux-weight 0 --unfreeze-uma-all --early-time-film-blocks 0,1,2,3,4,5,6,7,8,9 --head-depth 3 --attn-layers 0 \
  --xt-target-correction --xt-perturb-sigma 0.05 \
  --mover-start-prob 1 --mover-thresh 0.5 --mover-sigma 0.3 --mover-u0-prob 0.5 --inject-flag \
  --mover-all-prob 0.2 --mover-thresh-max 1.0 --mover-ball-prob 0.2 --mover-ball-rmin 3 --mover-ball-rmax 5 --align-com \
  --log-every 50 --save-every-steps 2000 --val-every-steps 2000 --max-val-records 4000 --num-workers 4 \
  $MODEL_ARGS ${RESUME_FROM:+--resume-from $RESUME_FROM}"

mkdir -p "$OUT"
echo "[uma_o3_symmetrised] $SLURM_JOB_NUM_NODES nodes, $WORLD GPUs, $BS records per GPU -> $OUT  $(date)"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
srun --unbuffered bash -c "
  export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 MATERIALSSADDLES_ROOT=$MATERIALSSADDLES_ROOT
  export MASTER_ADDR=$MASTER_ADDR MASTER_PORT=${MASTER_PORT:-29521}
  export RANK=\$SLURM_PROCID WORLD_SIZE=\$SLURM_NTASKS LOCAL_RANK=\$SLURM_LOCALID
  exec $PY -u $REPO/examples/MaterialsSaddles/train.py $ARGS" >> "$OUT/train.log" 2>&1
echo "[uma_o3_symmetrised] done $(date)"
