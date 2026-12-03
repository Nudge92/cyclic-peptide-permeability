#!/bin/bash
# Pull the M3 results back from the rented machine and verify that what arrived
# matches the original.
#     bash runpod/fetch_results.sh <shard> <host> <port> <expected_npz_count>
#
# This must exit 0 before the pod is shut down. sha256 is computed on the remote
# side and checked locally, so a file truncated in transit cannot pass.
# Nothing is merged into the local results/09_m3: those came from .venv on a
# 4060 Ti and these came from a pod on an RTX 2000 Ada, so the two cannot be
# paired.
set -u
SHARD="${1:?shard}"; HOST="${2:?host}"; PORT="${3:?port}"; WANT="${4:?expected npz count}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/results/32_m3_pod/$SHARD"
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ConnectTimeout=25 -o LogLevel=ERROR"
mkdir -p "$DEST/predictions"

echo "[$SHARD] remote listing and sha256"
ssh $SSHO -p "$PORT" root@"$HOST" \
  'cd /root/peptide/results/09_m3 && find . -name "*_pod*.npz" -o -name "*pod*.csv" -o -name "*pod*.json" -o -name "pod_queue.log" -o -name "pod_stages.tsv" | sort | xargs -r sha256sum' \
  > "$DEST/remote.sha256" || { echo "[$SHARD] remote listing failed"; exit 1; }
RN=$(grep -c "\.npz$" "$DEST/remote.sha256")
echo "[$SHARD] remote npz $RN (expected $WANT)"

echo "[$SHARD] transfer"
rsync -a --info=stats1 -e "ssh $SSHO -p $PORT" \
  --include='*/' --include='*pod*' --include='pod_queue.log' --include='pod_stages.tsv' --exclude='*' \
  root@"$HOST":/root/peptide/results/09_m3/ "$DEST/" || { echo "[$SHARD] rsync failed"; exit 1; }
ssh $SSHO -p "$PORT" root@"$HOST" 'cat /root/setup.log' > "$DEST/setup.log" 2>/dev/null
ssh $SSHO -p "$PORT" root@"$HOST" 'cat /root/peptide/runpod/run_m3.sh' > "$DEST/run_m3.sh.used" 2>/dev/null

echo "[$SHARD] integrity check (judged by exit code; a localised failure string cannot be grepped)"
( cd "$DEST" && sha256sum -c remote.sha256 > verify.out 2>&1 )
VRC=$?
BAD=$(grep -vc ": OK$" "$DEST/verify.out" 2>/dev/null || true)
echo "[$SHARD] sha256 -c rc=$VRC"
if [ "$VRC" -ne 0 ]; then echo "[$SHARD] integrity check failed - do not shut the pod down"; tail -5 "$DEST/verify.out"; exit 1; fi

LN=$(find "$DEST/predictions" -name "*_pod*.npz" | wc -l)
echo "[$SHARD] local npz $LN / hash-checked $RN / expected $WANT"
# While the job is still running, files keep appearing after the listing was
# taken. So "local has more" is normal and only "local has fewer" is an error.
# The hash check already passed for the whole listing that was taken.
[ "$LN" -ge "$RN" ] || { echo "[$SHARD] fewer files arrived than were hash-checked"; exit 1; }
if [ "$LN" -lt "$WANT" ]; then
  echo "[$SHARD] not finished yet ($LN/$WANT) - do not shut it down"; exit 2
fi
# To claim completion, check the remote is quiet too: a recount must agree.
sleep 5
RN2=$(ssh $SSHO -p "$PORT" root@"$HOST" 'ls /root/peptide/results/09_m3/predictions/ | grep -c "_pod.*\.npz$"' 2>/dev/null || echo -1)
echo "[$SHARD] remote recount $RN2"
[ "$RN2" -eq "$WANT" ] || { echo "[$SHARD] the remote count is still growing or disagrees"; exit 1; }
echo "[$SHARD] fetch complete - safe to shut down"
