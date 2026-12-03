#!/usr/bin/env bash
# The whole remaining workload, run ON the pod, sequentially.
#
#     tmux new -s run 'bash runpod/run_all.sh 2>&1 | tee runpod/run_all.log'
#
# Three rules are built in, all from the brief:
#   * GPU training runs one stage at a time -- never two at once.
#   * A stopped run resumes: each stage records its exit code in stages.tsv and
#     a re-run skips the stages that already succeeded, so a disconnect costs
#     only the stage that was interrupted.
#   * Every output carries the suffix "_pod", so nothing here overwrites a
#     locally measured result.  The local numbers are the baseline this run is
#     being compared against; losing them would destroy the comparison.
#
# It is driven from inside the pod on purpose.  A queue living on the laptop
# stops when the laptop sleeps while the pod keeps billing; that has already
# cost this project $48 once.
set -uo pipefail
cd "$(dirname "$0")/.."

# Activate the env we built, so this works in a fresh tmux shell where nothing
# has been sourced.  Without this the script would silently use the image's own
# python -- a different torch and a different RDKit -- and every number it
# produced would be incomparable with the local baseline.
if [ -z "${CONDA_PREFIX:-}" ] && command -v micromamba >/dev/null 2>&1; then
  export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
  eval "$(micromamba shell hook --shell bash)"
  micromamba activate admet || { echo "could not activate the admet env. Run setup_pod.sh first."; exit 1; }
fi

# --- thread budget, read from the cgroup rather than from nproc -------------
# A rented container shows the HOST's CPU count: this pod reports 112 from
# nproc, os.cpu_count() and sched_getaffinity, while its cgroup quota is 23.8
# cores.  Left alone, OpenMP, sklearn and XGBoost each start 112 threads
# against that quota -- 4.7x oversubscription.  This project has already
# measured a 22-28x slowdown from exactly that mistake, so the budget is taken
# from cpu.max and every thread-pool variable is pinned to it.
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r Q P < /sys/fs/cgroup/cpu.max
  if [ "$Q" != "max" ]; then
    NT=$(( Q / P ))
    [ "$NT" -lt 1 ] && NT=1
  fi
fi
NT="${NT:-$(nproc)}"
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" \
       NUMEXPR_NUM_THREADS="$NT" VECLIB_MAXIMUM_THREADS="$NT"
echo "thread budget $NT  (nproc says $(nproc), but the cgroup quota is the real limit)"

PY="${PY:-python}"
MACHINE="${MACHINE:-$(hostname)_pod}"
TAG="${TAG:-pod}"
STAGE_LOG=runpod/stages.tsv
[ -f "$STAGE_LOG" ] || printf 'stage\tstarted\tended\tseconds\texit\n' > "$STAGE_LOG"

banner () { printf '\n==== %s  %s ====\n' "$1" "$(date +%H:%M:%S)"; }

stage () {                      # stage <name> <command...>
  local name="$1"; shift
  if awk -F'\t' -v n="$name" '$1==n && $5==0 {found=1} END {exit !found}' "$STAGE_LOG"; then
    banner "$name - already succeeded, skipped"; return 0
  fi
  banner "$name"
  local t0 s rc
  t0=$(date +%s); s=$(date +%H:%M:%S)
  "$@"; rc=$?
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$s" "$(date +%H:%M:%S)" "$(( $(date +%s) - t0 ))" "$rc" >> "$STAGE_LOG"
  [ "$rc" -eq 0 ] || echo "$name failed (exit code $rc) - recorded in stages.tsv as it is, not hidden."
  return "$rc"
}

# --- 0. the versions must match, or nothing below is comparable -------------
stage env_check "$PY" runpod/check_env.py runpod/pin_critical.txt || {
  echo "the versions differ. Running now would produce a table that cannot be compared with the local one. Stopping."; exit 1; }

# --- 1. resource log for the whole run, in the background -------------------
nohup "$PY" scripts/27_resource_log.py --interval 60 --minutes 720 \
      > runpod/reslog.out 2>&1 &
echo "resource logger PID $! -> results/27_resources/resource_usage.csv"

# --- 2. a small benchmark before the big compute (brief, instruction 11) ----
stage benchmark "$PY" scripts/22_benchmark_4d.py --n 40 || exit 1

# --- 3. M5, all 21 split-seeds, measured on THIS machine --------------------
stage m5_oof "$PY" -u scripts/25_train_m5_oof.py \
      --folds 5 --machine "$MACHINE" --tag "$TAG" || exit 1

# --- 4. the tabular arm ladder, 4D arms included ----------------------------
stage tabular_4d "$PY" -u scripts/05_train_tabular.py \
      --models M1 M4-static M4-summary M4-water M4-hexane M4-delta M4-ensemble M4-all3d \
      --tag "$TAG" --n-jobs "$NT"

# --- 5. remaining GPU work, strictly one at a time --------------------------
#     M3 at five seeds answers the reproducibility question; M3-nostereo is the
#     stereochemistry ablation.  Both in one call so the graphs are built once.
stage m3_and_stereo "$PY" -u scripts/09_train_m3.py \
      --arms M3 M3-nostereo --seeds 0 1 2 3 4 --tag "$TAG"

banner "all stages finished"
column -t -s$'\t' "$STAGE_LOG" 2>/dev/null || cat "$STAGE_LOG"
echo
echo "fetch these:  results/  runpod/stages.tsv  runpod/run_all.log"
echo "stop or remove the pod now. An idle pod keeps billing."
