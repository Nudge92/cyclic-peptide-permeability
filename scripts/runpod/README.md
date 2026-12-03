# Running the remaining work on a rented pod

This folder holds the queue that finished the GPU work on rented machines
(RunPod). It is included because part of the reported numbers were measured
there, and the measurement conditions are part of the result.

## 1. What was rented, and why

| Measurement | Value | Source |
|---|---:|---|
| VRAM during M5 training | 296 MiB | `nvidia-smi`, measured |
| Peak VRAM during 4D feature extraction | 1,674 MiB | `results/22_benchmark_4d/` |
| Local GPU | 7,797 MiB (RTX 4060 Ti) | same |
| Local physical cores | 8 (16 logical) | same |

The bottleneck is CPU, not GPU. A larger GPU only costs money. The rented pods
were mid-range GPUs with generous vCPU counts (RTX 2000 Ada, secure cloud).

## 2. What was sent: 24 MB

```bash
bash scripts/runpod/bundle.sh /tmp/peptide_pod_bundle.tar.gz
```

The 1.6 GB `CycPeptMPDB-4D.zip` was **not** sent. It had already been reduced to
features (`results/23_4d_traj/traj_features.csv`, 10,320 rows, 0 failures), and
the manifest carries the DOI and the published md5, so a pod can re-download it.
Model weights were not sent either, so that a locally fitted model could not be
mixed into a pod-measured table.

## 3. On the pod

```bash
tar -xzf peptide_pod_bundle.tar.gz -C ~/work && cd ~/work
bash scripts/runpod/setup_pod.sh      # rebuild the env, then check versions
tmux new -s run 'bash scripts/runpod/run_all.sh 2>&1 | tee runpod/run_all.log'
```

What `run_all.sh` guarantees:

* **It does not start if the library versions differ from the local ones.** The
  RDKit descriptor list has had 208, 210 and 217 entries across releases, so a
  table produced in a mismatched environment looks fine and is incomparable.
* **One GPU training stage at a time.**
* **It resumes after a disconnect.** Each stage records its exit code in
  `stages.tsv`; a stage that already succeeded is not re-run. Failures are kept,
  not deleted.
* **Every output carries the `_pod` suffix,** so a pod run never overwrites a
  local measurement.
* **The queue lives inside the pod.** A queue on the laptop stops when the
  laptop sleeps while the pod keeps billing. That mistake cost this project $48
  once.

## 4. Fetching the results, and shutting the pod down

`fetch_results.sh` computes sha256 on the remote side and verifies it locally,
so a truncated transfer cannot pass. It also refuses to report success while the
remote file count is still growing. The pod must be stopped afterwards; an idle
pod keeps billing.

## 5. The machine difference is recorded, not averaged away

This project measured that refitting M3 with the **same seed on the same
machine** moves MAE by up to 0.38 (`results/32_judge_pod/01_reproducibility.csv`).
A different machine can move it further. Therefore:

* every M5 metric row carries a `machine` column;
* the 18 local split-seed runs are sealed in
  `results/25_m5_oof/metrics_local.csv`, and the pod re-measured all 21;
* the reports state the machine difference as a result in its own right. The
  two tables are never averaged together.

## Files

| File | Role |
|---|---|
| `bundle.sh` | build the 24 MB transfer bundle; check it carries no credentials |
| `setup_pod.sh` | rebuild the environment on the pod |
| `check_env.py` | version match check (exit code 1 on mismatch) |
| `run_all.sh` | the sequential queue that runs inside the pod |
| `run_m3.sh` | the M3 reproducibility and stereochemistry queue |
| `fetch_results.sh` | pull results back and verify their checksums |
| `pin_critical.txt` | the versions that must match |
| `pin_admet_freeze.txt` | the full pip freeze |
| `stages.tsv` | per-stage start, end, duration, exit code (written on the pod) |
