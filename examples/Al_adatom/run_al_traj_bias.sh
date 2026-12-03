#!/bin/bash
# The trajectory bias (saddleflow/flow/traj_bias.py, sample.py --traj_bias) at inference on the Al(100) + adatom minimum,
# with the FM2 + flags Al fine-tune. Nothing is trained. Metadynamics-style hills along the trajectories of the draws
# already made turn later draws away from the hops earlier ones took; the question is whether repeated draws at the
# same centre atom then find more distinct saddles, without the endpoints getting worse.
#
# Every setting is one sample.py ball run of the same N draws (seed 0: the same centre atom and start noise for draw j,
# as the earlier plain-sampling run $BASELINE), so differences come from the bias alone:
#     plain                no bias: $BASELINE itself, linked rather than resampled (the smoke found this code
#                          reproduces it to 7e-5 A, the difference between GPU types)
#     traj_bias            hills along each draw's predicted-endpoint path, 20 deg wide, well-tempered, first pass only
#     traj_bias_symmetric  the same, plus copies of every hill under the 7 in-plane operations about the adatom, so a
#                          hop also blocks its copies at the other orientations
#     traj_bias_endpoint   hills at the endpoints only: does the path part of the idea matter?
#     traj_bias_narrow     6 deg hills, about the size of SPELL's 0.3 A ball seen from the minimum: was width what
#                          SPELL lacked?
#     traj_bias_strength<S> the default with strength S deg instead of 10: how strongly to turn (20, 30, 45, 60)
#     traj_bias_state      the state biased instead of the prediction, the literal tube around the trajectories (smoke
#                          only: early in a draw the state is too close to the start for the bias to act)
# Every setting is sampled as a chain of short GPU jobs of CHUNK draws (sample.py --draws), each continuing from the
# previous one's hills: the same draws as one long run, but short jobs start within hours on a busy cluster where a
# long one can wait days. The last job of a chain joins the pieces into <setting>/endpoints.traj. A piece or setting
# already done is skipped, so sample-submit again picks up where a chain stopped.
# Then traj_bias_report.py (endpoints: distinct structures and classes, repeats and discovery per centre, endpoint
# forces, what the bias did) and, for SELLA_SETTINGS, eval_connected_uncond.py on the first N_SELLA endpoints
# (lowest-modes curvature, 2 eV limit) and the same report on the Sella-verified saddles.
#
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh smoke-submit       # one GPU, ~30 min
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh sample-submit      # chains of short jobs, report
#     ACCOUNT=<allocation> bash examples/Al_adatom/run_al_traj_bias.sh connected-submit   # Sella, then report
#     bash examples/Al_adatom/run_al_traj_bias.sh report                                   # CPU, a few minutes
#     ACCOUNT=<allocation> SAMPLE_SETTINGS="traj_bias traj_bias_strength30" bash examples/Al_adatom/run_al_traj_bias.sh sample-submit
#
# Launch from a pinned worktree (REPO defaults to the folder holding this script): a queued job runs whatever code
# REPO holds when it starts. On another cluster set DATA, CACHE, PYTHON, MODEL, BASELINE and the sbatch settings below
# (every one can be given in the environment).
#
# Where everything goes (RESULTS=$DATA/results/al_traj_bias):
#     $RESULTS/<setting>/endpoints.traj, hills.npz, traj_bias.json    sample.py (joined from <setting>/pieces/<start>/)
#     $RESULTS/connected/<setting>/                                    eval_connected_uncond.py
#     $RESULTS/report.txt                                              traj_bias_report.py
#     $RESULTS/smoke/                                                  the smoke: small runs, report.txt, baseline check
#     $RESULTS/logs/
set -euo pipefail

N=${N:-2000}                    # ball draws per setting, as $BASELINE
N_SMOKE=${N_SMOKE:-160}         # 10 batches: the later ones see the hills of the earlier ones
SEED=${SEED:-0}                 # as $BASELINE
BATCH=${BATCH:-16}              # as $BASELINE; hills are dropped between batches
VARIANTS="traj_bias traj_bias_symmetric traj_bias_endpoint traj_bias_narrow"
STRENGTHS="traj_bias_strength20 traj_bias_strength30 traj_bias_strength45 traj_bias_strength60"
SAMPLE_SETTINGS=${SAMPLE_SETTINGS:-"$VARIANTS $STRENGTHS"}   # plain is $BASELINE, linked
CHUNK=${CHUNK:-256}             # draws per GPU job (a multiple of BATCH): about 30 min on an A40, 10 on a B200
SETTINGS=${SETTINGS:-"plain $VARIANTS $STRENGTHS"}    # in the report, in this order; plain first (the swap tests' reference)
SMOKE_SETTINGS=${SMOKE_SETTINGS:-"plain traj_bias traj_bias_symmetric traj_bias_state"}
SELLA_SETTINGS=${SELLA_SETTINGS:-"plain traj_bias"}
N_SELLA=${N_SELLA:-1000}        # the first N_SELLA draws of each, as run_al_connected.sh
HESSIAN=lowest; N_MODES=3; MAX_BARRIER=2.0; COUNT_BARRIER=1.0; WORKERS=${WORKERS:-8}

PARTITION=${PARTITION:-gpu}
SAMPLE_GPU=${SAMPLE_GPU:-"b200|rtxpro6000|a100_80gb|a40|a6000"}   # 48 GB or more: batch 16 of 385 atoms on UMA-M
SAMPLE_TIME=${SAMPLE_TIME:-00:50:00}    # per CHUNK draws: 2000 ball draws take 55 min on a B200, 3.4 h on an A40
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

[ -d "${TMPDIR:-}" ] || TMPDIR=/tmp
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 TMPDIR
export HF_HOME=$CACHE/huggingface PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}

flags() {
    case "$1" in
        plain)               echo "" ;;
        traj_bias)           echo "--traj_bias" ;;
        traj_bias_symmetric) echo "--traj_bias --traj_bias_symmetric" ;;
        traj_bias_endpoint)  echo "--traj_bias --traj_bias_deposit endpoint" ;;
        traj_bias_narrow)    echo "--traj_bias --traj_bias_width 6" ;;
        traj_bias_state)     echo "--traj_bias --traj_bias_on state" ;;
        traj_bias_strength*) local v=${1#traj_bias_strength}
                             [[ $v =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "bad strength in $1" >&2; exit 1; }
                             echo "--traj_bias --traj_bias_strength $v" ;;
        *) echo "unknown setting $1" >&2; exit 1 ;;
    esac
}

sample() {      # sample <setting> <draws> <out> [more sample.py arguments; default: the setting's flags]
    local s=$1 n=$2 out=$3; shift 3
    [ $# -gt 0 ] || set -- $(flags "$s")
    "$PYTHON" -u examples/Al_adatom/sample.py --model "$MODEL" --mode ball --n "$n" --seed $SEED --batch-size $BATCH \
        --endpoint-fmax "$@" --out "$out"
}

piece() {       # piece <setting> <start> <stop>: draws start..stop-1, continuing from the previous piece's hills
    local s=$1 start=$2 stop=$3 dir=$RESULTS/$1/pieces
    local out=$dir/$(printf %05d $start) args prev t0
    if [ -f "$out/endpoints.traj" ]; then echo "$s $start:$stop: done already"; return; fi
    args=($(flags "$s"))
    if [ "$start" -gt 0 ] && [[ " ${args[*]} " == *" --traj_bias "* ]]; then
        prev=$dir/$(printf %05d $((start - CHUNK)))
        [ -f "$prev/hills.npz" ] || { echo "no $prev/hills.npz to continue from" >&2; exit 1; }
        args=(--traj_bias --traj_bias_hills "$prev/hills.npz")          # the settings come with the hills
        [[ " $(flags "$s") " == *" --traj_bias_symmetric "* ]] && args+=(--traj_bias_symmetric)
    fi
    t0=$(date +%s)
    sample "$s" $N "$out" --draws $start:$stop "${args[@]}"
    echo "$s $start:$stop: $(( $(date +%s) - t0 )) s"
}

join_pieces() { # join_pieces <setting>: the pieces' endpoints as one run, with the last piece's hills
    local dir=$RESULTS/$1 last f
    last=$(ls -d "$dir"/pieces/* | sort | tail -1)
    "$PYTHON" - "$dir" $N <<'EOF'
import sys
from pathlib import Path
from ase.io import read, write
dir, n = Path(sys.argv[1]), int(sys.argv[2])
ends = [e for p in sorted((dir / "pieces").iterdir()) for e in read(p / "endpoints.traj", ":")]
assert [e.info["draw"] for e in ends] == list(range(n)), "pieces missing or out of order"
write(dir / "endpoints.traj", ends)
print(f"{len(ends)} endpoints -> {dir}/endpoints.traj")
EOF
    for f in hills.npz traj_bias.json; do [ -f "$last/$f" ] && cp "$last/$f" "$dir/$f"; done
    return 0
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
        --mem=32G --time=03:00:00 --no-requeue --parsable $LOGS --job-name=al_traj_bias_report \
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
        # plain is the earlier run itself (same seed and draws), linked rather than sampled again
        if [ ! -e "$RESULTS/plain" ]; then
            [ -f "$BASELINE/endpoints.traj" ] || { echo "no $BASELINE/endpoints.traj to link as plain" >&2; exit 1; }
            ln -s "$BASELINE" "$RESULTS/plain"; echo "plain: linked $BASELINE"
        fi
        [ $((CHUNK % BATCH)) -eq 0 ] || { echo "CHUNK must be a multiple of BATCH" >&2; exit 1; }
        for s in $SAMPLE_SETTINGS; do flags "$s" > /dev/null; done      # a typo fails here, not hours into a job
        ids=()
        for s in $SAMPLE_SETTINGS; do
            if [ -f "$RESULTS/$s/endpoints.traj" ]; then echo "$s: done already"; continue; fi
            prev=""; chain=""
            for ((start = 0; start < N; start += CHUNK)); do
                stop=$(( start + CHUNK < N ? start + CHUNK : N ))
                if [ -f "$RESULTS/$s/pieces/$(printf %05d $start)/endpoints.traj" ] && [ $stop -lt $N ]; then continue; fi
                prev=$(SETTING=$s START=$start STOP=$stop sbatch --account=$ACCOUNT --partition=$PARTITION --nodes=1 \
                    --ntasks=1 --gres=gpu:1 --constraint="$SAMPLE_GPU" --cpus-per-task=8 --mem=64G --time=$SAMPLE_TIME \
                    --no-requeue --parsable $LOGS --job-name=al_traj_bias_${s}_$start ${prev:+--dependency=afterok:$prev} \
                    --export=ALL,REPO=$REPO "$SCRIPT" sample)
                chain+=" $prev"
            done
            ids+=($prev); echo "$s: jobs$chain -> $RESULTS/$s"
        done
        if [ ${#ids[@]} -gt 0 ]; then submit_report "$(IFS=:; echo "${ids[*]}")"; fi ;;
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
    sample)   provenance; : "${SETTING:?}" "${START:?}" "${STOP:?}"; nvidia-smi --query-gpu=name --format=csv,noheader
              piece "$SETTING" "$START" "$STOP"
              if [ "$STOP" -eq "$N" ]; then join_pieces "$SETTING"; fi ;;
    evaluate) provenance; : "${SETTING:?}"; evaluate "$SETTING" ;;
    report)   provenance; report "$RESULTS" "$SETTINGS" ;;
    *) echo "usage: $0 smoke-submit | sample-submit | connected-submit | report" >&2; exit 1 ;;
esac
