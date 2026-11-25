#!/bin/bash
# The trajectory bias (saddleflow/flow/traj_bias.py, sample.py --traj_bias) at inference on the Al(100) + adatom minimum,
# with the FM2 + flags Al fine-tune. Nothing is trained. Metadynamics-style hills along the trajectories of the draws
# already made turn later draws away from the hops earlier ones took; the question is whether repeated draws at the
# same centre atom then find more distinct saddles, without the endpoints getting worse.
#
# Every setting is one sample.py ball run of the same N draws (seed 0: the same centre atom and start noise for draw j,
# as the earlier plain-sampling run $BASELINE), so differences come from the bias alone:
#     plain                no bias (should reproduce $BASELINE; the smoke checks it)
#     traj_bias            hills along each draw's predicted-endpoint path, 20 deg wide, well-tempered, first pass only
#     traj_bias_symmetric  the same, plus copies of every hill under the 7 in-plane operations about the adatom, so a
#                          hop also blocks its copies at the other orientations
#     traj_bias_endpoint   hills at the endpoints only: does the path part of the idea matter?
#     traj_bias_narrow     6 deg hills, about the size of SPELL's 0.3 A ball seen from the minimum: was width what
#                          SPELL lacked?
#     traj_bias_state      the state biased instead of the prediction: the literal tube around the trajectories
# Then traj_bias_report.py (endpoints: distinct structures and classes, repeats and discovery per centre, endpoint
# forces, what the bias did) and, for SELLA_SETTINGS, eval_connected_uncond.py on the first N_SELLA endpoints
# (lowest-modes curvature, 2 eV limit) and the same report on the Sella-verified saddles.
#
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh smoke-submit       # one GPU, ~30 min
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh sample-submit      # every setting, then report
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh connected-submit   # Sella, then report
#     bash examples/Al_adatom/run_al_traj_bias.sh report                                   # CPU, a few minutes
#     ACCOUNT=<allocation> SETTINGS="plain traj_bias" bash examples/Al_adatom/run_al_traj_bias.sh sample-submit
#
# Launch from a pinned worktree (REPO defaults to the folder holding this script): a queued job runs whatever code
# REPO holds when it starts. On another cluster set DATA, CACHE, PYTHON, MODEL, BASELINE and the sbatch settings below
# (every one can be given in the environment).
#
# Where everything goes (RESULTS=$DATA/results/al_traj_bias):
#     $RESULTS/<setting>/endpoints.traj, hills.npz, traj_bias.json    sample.py
#     $RESULTS/connected/<setting>/                                    eval_connected_uncond.py
#     $RESULTS/report.txt                                              traj_bias_report.py
#     $RESULTS/smoke/                                                  the smoke: small runs, report.txt, baseline check
#     $RESULTS/logs/
set -euo pipefail

N=${N:-2000}                    # ball draws per setting, as $BASELINE
N_SMOKE=${N_SMOKE:-160}         # 10 batches: the later ones see the hills of the earlier ones
SEED=${SEED:-0}                 # as $BASELINE
BATCH=${BATCH:-16}              # as $BASELINE; hills are dropped between batches
SETTINGS=${SETTINGS:-"plain traj_bias traj_bias_symmetric traj_bias_endpoint traj_bias_narrow traj_bias_state"}
SMOKE_SETTINGS=${SMOKE_SETTINGS:-"plain traj_bias traj_bias_symmetric traj_bias_state"}
SELLA_SETTINGS=${SELLA_SETTINGS:-"plain traj_bias"}
N_SELLA=${N_SELLA:-1000}        # the first N_SELLA draws of each, as run_al_connected.sh
HESSIAN=lowest; N_MODES=3; MAX_BARRIER=2.0; COUNT_BARRIER=1.0; WORKERS=${WORKERS:-8}

PARTITION=${PARTITION:-gpu}
SAMPLE_GPU=${SAMPLE_GPU:-"b200|rtxpro6000|a100_80gb"}
SAMPLE_TIME=${SAMPLE_TIME:-02:30:00}    # plain sampling: 2000 ball draws in about 55 min on a B200
SMOKE_TIME=${SMOKE_TIME:-00:45:00}
EVAL_GPU=${EVAL_GPU:-"b200|rtxpro6000|a100_80gb|a100_40gb|a40|a6000"}
EVAL_TIME=${EVAL_TIME:-24:00:00}        # about 0.5 GPU-min per endpoint; reruns resume from results.jsonl
CPU_PARTITION=${CPU_PARTITION:-standard}

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd "$HERE/../.." && pwd)}
SCRIPT=$REPO/examples/Al_adatom/run_al_traj_bias.sh
DATA=${DATA:-/scratch/gqs7zr/saddleflow}
CACHE=${CACHE:-/scratch/gqs7zr/cache}
PYTHON=${PYTHON:-/home/gqs7zr/.conda/envs/saddleflow/bin/python}
MODEL=${MODEL:-$DATA/ckpts/al_fm2_ft_plain/release}
BASELINE=${BASELINE:-$DATA/results/al_conv_layer_separation/plain/ball}
RESULTS=${RESULTS:-$DATA/results/al_traj_bias}

export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR=${TMPDIR:-/tmp}
export HF_HOME=$CACHE/huggingface
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}

flags() {
    case "$1" in
        plain)               echo "" ;;
        traj_bias)           echo "--traj_bias" ;;
        traj_bias_symmetric) echo "--traj_bias --traj_bias_symmetric" ;;
        traj_bias_endpoint)  echo "--traj_bias --traj_bias_deposit endpoint" ;;
        traj_bias_narrow)    echo "--traj_bias --traj_bias_width 6" ;;
        traj_bias_state)     echo "--traj_bias --traj_bias_on state" ;;
        *) echo "unknown setting $1" >&2; exit 1 ;;
    esac
}

sample() {      # sample <setting> <draws> <out>
    "$PYTHON" -u examples/Al_adatom/sample.py --model "$MODEL" --mode ball --n "$2" --seed $SEED --batch-size $BATCH \
        --endpoint-fmax $(flags "$1") --out "$3"
}

report() {      # report <directory holding the settings> <settings>: every sample.py run there, and its Sella checks
    local dir=$1 runs=() conn=() s
    for s in $2; do
        [ -f "$dir/$s/endpoints.traj" ] && runs+=("$s=$dir/$s")
        [ -f "$dir/connected/$s/results.json" ] && conn+=("$s=$dir/connected/$s")
    done
    [ ${#runs[@]} -gt 0 ] || { echo "no sample.py runs in $dir" >&2; exit 1; }
    if [ ${#conn[@]} -gt 0 ]; then conn=(--connected "${conn[@]}"); fi
    "$PYTHON" -u examples/Al_adatom/traj_bias_report.py "${runs[@]}" "${conn[@]}" --barrier $COUNT_BARRIER \
        --out "$dir/report.txt"
}

smoke() {
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    "$PYTHON" -m pytest -q -p no:warnings tests/test_traj_bias.py      # on a GPU: also the GPU hill store
    local s t0
    for s in $SMOKE_SETTINGS; do
        t0=$(date +%s)
        sample "$s" $N_SMOKE "$RESULTS/smoke/$s"
        echo "$s: $(( $(date +%s) - t0 )) s for $N_SMOKE draws"
    done
    # Does plain sampling with this code give the earlier baseline's draws? Then its Sella checks can be reused.
    "$PYTHON" - "$RESULTS/smoke/plain/endpoints.traj" "$BASELINE/endpoints.traj" <<'EOF'
import sys
import numpy as np
from ase.io import read
new, old = read(sys.argv[1], ":"), read(sys.argv[2], f":{len(read(sys.argv[1], ':'))}")
same_centres = [a.info.get("centre") for a in new] == [b.info.get("centre") for b in old]
d = max(float(np.abs(a.positions - b.positions).max()) for a, b in zip(new, old))
print(f"plain vs the baseline's first {len(new)} draws: same centres {same_centres}, largest position difference {d:.2e} A")
EOF
    report "$RESULTS/smoke" "$SMOKE_SETTINGS"
}

evaluate() {    # evaluate <setting>: Sella and the connection check on its first N_SELLA endpoints
    local out=$RESULTS/connected/$1
    nvidia-smi --query-gpu=name --format=csv,noheader
    [ -f "$out/endpoints.json" ] || "$PYTHON" -u examples/Al_adatom/connected_inputs.py --samples "$RESULTS/$1" \
        --model "$MODEL" --n $N_SELLA --out "$out"
    "$PYTHON" -u examples/MaterialsSaddles/eval_connected_uncond.py --model "$MODEL" \
        --dataset examples/Al_adatom/al_triplets.traj --n_evals $N_SELLA --hessian $HESSIAN --n-modes $N_MODES \
        --max-barrier $MAX_BARRIER --workers $WORKERS --out-dir "$out"
}

submit_common() {
    : "${ACCOUNT:?Pass ACCOUNT=<allocation>}"
    mkdir -p "$RESULTS/logs"
    LOGS="--output=$RESULTS/logs/%x_%j.out --error=$RESULTS/logs/%x_%j.err"
}

submit_report() {   # submit_report <dependency ids>: the report once they have all ended
    echo "report $(sbatch --account=$ACCOUNT --partition=$CPU_PARTITION --nodes=1 --ntasks=1 --cpus-per-task=2 \
        --mem=16G --time=01:00:00 --no-requeue --parsable $LOGS --job-name=al_traj_bias_report \
        --dependency=afterany:$1 --export=ALL,REPO=$REPO "$SCRIPT" report) -> $RESULTS/report.txt"
}

cd "$REPO"
provenance() { echo "repo $REPO"; git log -1 --format="code: %h %s"; git status --short -uno | sed 's/^/  uncommitted: /'; }
case "${1:-}" in
    smoke-submit)
        submit_common
        echo "smoke $(sbatch --account=$ACCOUNT --partition=$PARTITION --nodes=1 --ntasks=1 --gres=gpu:1 \
            --constraint="$SAMPLE_GPU" --cpus-per-task=8 --mem=64G --time=$SMOKE_TIME --no-requeue --parsable $LOGS \
            --job-name=al_traj_bias_smoke --export=ALL,REPO=$REPO "$SCRIPT" smoke) -> $RESULTS/smoke/report.txt" ;;
    sample-submit)
        submit_common
        ids=()
        for s in $SETTINGS; do
            j=$(sbatch --account=$ACCOUNT --partition=$PARTITION --nodes=1 --ntasks=1 --gres=gpu:1 \
                --constraint="$SAMPLE_GPU" --cpus-per-task=8 --mem=64G --time=$SAMPLE_TIME --no-requeue --parsable \
                $LOGS --job-name=al_traj_bias_$s --export=ALL,REPO=$REPO,SETTING=$s "$SCRIPT" sample)
            ids+=($j); echo "$s: sample $j -> $RESULTS/$s"
        done
        submit_report "$(IFS=:; echo "${ids[*]}")" ;;
    connected-submit)
        submit_common
        ids=()
        for s in $SELLA_SETTINGS; do
            [ -f "$RESULTS/$s/endpoints.traj" ] || { echo "no $RESULTS/$s/endpoints.traj: sample $s first" >&2; exit 1; }
            j=$(sbatch --account=$ACCOUNT --partition=$PARTITION --nodes=1 --ntasks=1 --gres=gpu:1 \
                --constraint="$EVAL_GPU" --cpus-per-task=10 --mem=48G --time=$EVAL_TIME --no-requeue --parsable \
                $LOGS --job-name=al_traj_bias_connected_$s --export=ALL,REPO=$REPO,SETTING=$s "$SCRIPT" evaluate)
            ids+=($j); echo "$s: Sella $j -> $RESULTS/connected/$s"
        done
        submit_report "$(IFS=:; echo "${ids[*]}")" ;;
    smoke)    provenance; smoke ;;
    sample)   provenance; : "${SETTING:?}"; nvidia-smi --query-gpu=name --format=csv,noheader
              sample "$SETTING" $N "$RESULTS/$SETTING" ;;
    evaluate) provenance; : "${SETTING:?}"; evaluate "$SETTING" ;;
    report)   provenance; report "$RESULTS" "$SETTINGS" ;;
    *) echo "usage: $0 smoke-submit | sample-submit | connected-submit | report" >&2; exit 1 ;;
esac
