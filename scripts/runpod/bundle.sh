#!/usr/bin/env bash
# Build the transfer bundle for a rented pod.  Run from the project root:
#     bash runpod/bundle.sh
#
# What goes in: code, configs, tests, the processed data and the 4D features
# already extracted from the archive.  What stays home, and why:
#   data/raw_4d/CycPeptMPDB-4D.zip  1.6 GB -- already reduced to
#       results/23_4d_traj/traj_features.csv (10,320 rows, 0 failures) and
#       data/processed/features/cycpep4d_traj.npz.  The manifest carries the
#       DOI and the published md5, so the pod can re-download it if ever needed.
#   .venv / conda env  -- rebuilt on the pod from pin_admet_freeze.txt.
#   artifacts/ model weights -- the pod retrains; shipping them would invite
#       mixing a locally fitted model into a pod-measured table.
#   .git, caches, logs.
# No credential file is included.  The pod gets no API key from this bundle.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-/tmp/peptide_pod_bundle.tar.gz}"

tar --exclude-vcs \
    --exclude='data/raw_4d' \
    --exclude='artifacts' \
    --exclude='.venv' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.pytest_cache' \
    --exclude='review_package' \
    --exclude='review_package.zip' \
    -czf "$OUT" \
    src scripts configs tests docs runpod \
    data/raw data/processed \
    results/23_4d_traj results/22_benchmark_4d results/26_dual_block \
    results/25_m5_oof/metrics_local.csv \
    requirements.txt STATUS.md AGENTS.md DATA_SPEC.md 2>/dev/null || true

echo "bundle: $OUT"
ls -la "$OUT"
echo "sha256: $(sha256sum "$OUT" | cut -d' ' -f1)"
echo
echo "checking that no credential file is inside:"
if tar -tzf "$OUT" | grep -iE 'config\.toml|\.env$|credential|id_rsa|\.pem$|apikey|api_key' ; then
  echo "inspect the entries above - they may be credentials"; exit 1
else
  echo "  none found"
fi
