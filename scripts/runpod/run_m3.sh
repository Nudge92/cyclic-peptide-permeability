#!/bin/bash
# M3 reproducibility and the stereochemistry ablation, all re-run from scratch
# on the rented machine.
#
# Why re-run everything: M3 does not reproduce even at a fixed seed
# (nondeterministic CUDA kernels), and the size of that nondeterminism depends
# on the GPU model and the torch build. Pairing a prediction made on the local
# 4060 Ti with one made on a rented GPU would mix "nondeterminism" with
# "hardware difference". On 2026-12-01 a mixed environment cost 170 discarded
# runs. So the 93 local runs are left untouched and every comparison closes
# inside this one machine.
#
# Each stage records its exit code in stages.tsv, so a re-run after an
# interruption continues where it stopped (script 09 skips training when the
# prediction file already exists).
set -u
cd "$(dirname "$0")/.."

SPLITS="butina_cluster_seed0 butina_cluster_seed1 butina_cluster_seed2 neardup_component_seed0 neardup_component_seed1 neardup_component_seed2 publication_holdout_2013_CHUGAI publication_holdout_2016_Furukawa publication_holdout_2018_Naylor publication_holdout_2020_Townsend publication_holdout_2021_Kelly publication_holdout_2022_Bhardwaj publication_holdout_2022_Taechalertpaisarn publication_holdout_2024_Faris random_group_skeleton_seed0 random_group_skeleton_seed1 random_group_skeleton_seed2 random_group_structure_seed0 random_group_structure_seed1 random_group_structure_seed2"
PY=python
OUT=results/09_m3
mkdir -p "$OUT"
ST="$OUT/pod_stages.tsv"
LOG="$OUT/pod_queue.log"
touch "$ST"

# A rented container reports the HOST CPU count (nproc says 112 while the
# allocation is 23.8 cores). Threads must follow the cgroup quota, or OpenMP,
# sklearn and XGBoost each oversubscribe it by 4.7x. cgroup v2 first, v1 as the
# fallback. Measured (2026-12-01, RTX 2000 Ada pod): nproc 48,
# sched_getaffinity 48, real quota 5.1 cores -> both lied. Only v1 was true.
NT=""
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r Q P < /sys/fs/cgroup/cpu.max
  if [ "$Q" != "max" ]; then NT=$(( Q / P )); fi
elif [ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]; then
  Q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)
  P=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)
  if [ "$Q" -gt 0 ] 2>/dev/null; then NT=$(( Q / P )); fi
fi
[ -n "$NT" ] && [ "$NT" -lt 1 ] && NT=1
if [ -z "$NT" ]; then
  echo "could not read the CPU quota. Using nproc=$(nproc) risks oversubscription." >&2
  NT=$(nproc)
fi
export OMP_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" \
       NUMEXPR_NUM_THREADS="$NT" VECLIB_MAXIMUM_THREADS="$NT"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"   # required by the --deterministic stage
echo "threads $NT (nproc $(nproc))" | tee -a "$LOG"

done_already () { grep -qP "^$1\t0$" "$ST"; }

run () {
  local name="$1"; shift
  if done_already "$name"; then echo "=== $name already done, skipped ===" | tee -a "$LOG"; return 0; fi
  echo "=== $name start $(date -u +%H:%M:%S) ===" | tee -a "$LOG"
  $PY scripts/09_train_m3.py --splits $SPLITS "$@" >> "$LOG" 2>&1
  local rc=$?
  echo "=== $name end rc=$rc $(date -u +%H:%M:%S) ===" | tee -a "$LOG"
  printf '%s\t%s\n' "$name" "$rc" >> "$ST"
  return $rc
}

# 0) does the environment match the local pins? If not, nothing runs.
echo "=== env_check ===" | tee -a "$LOG"
$PY runpod/check_env.py 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
  echo "environment mismatch - training will not start" | tee -a "$LOG"; exit 1
fi

# 1) the main M3 run: seeds 0-4, 20 splits (100 runs)
run m3_base      --arms M3           --seeds 0 1 2 3 4 --tag pod

# 2) stereochemistry removed: seeds 0-4, 20 splits (100 runs)
run nostereo     --arms M3-nostereo  --seeds 0 1 2 3 4 --tag pod_nostereo

# 3) determinism measurement: seeds 0-2 again on the same machine (60 runs)
#    The (1)-(3) pairs answer "how far does a same-seed refit move?".
run m3_repeat    --arms M3           --seeds 0 1 2     --tag pod_repeat

# 4) check the remedy: --deterministic twice. Must be bit-identical. (40 runs)
run det_a        --arms M3 --seeds 0 --tag pod_det_a --deterministic
run det_b        --arms M3 --seeds 0 --tag pod_det_b --deterministic

echo "whole queue finished $(date -u +%H:%M:%S)" | tee -a "$LOG"
cat "$ST"
