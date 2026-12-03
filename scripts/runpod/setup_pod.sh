#!/usr/bin/env bash
# Recreate the measured environment on a freshly rented pod, exactly.
#     bash runpod/setup_pod.sh
#
# Exact matters here.  The numbers this project reports depend on library
# versions -- RDKit's descriptor list has been 208, 210 and 217 across releases,
# and slicing a 217-long list as if it were 210 returns wrong values without
# raising.  So this builds python 3.12.13 specifically, installs the pinned set,
# and then refuses to continue on any mismatch rather than producing a table
# nobody can compare with the local one.
#
# It does NOT reuse the local pip freeze.  That freeze had 205 lines, carried
# packages from unrelated projects, and contained
#     packaging @ file:///home/conda/feedstock_root/...
# which pip cannot install anywhere but the machine that built it.
set -euo pipefail
cd "$(dirname "$0")/.."

PYVER=3.12.13
ENVNAME=admet

# --- micromamba, so the python patch version is ours to choose ---------------
if ! command -v micromamba >/dev/null 2>&1; then
  echo "installing micromamba"
  mkdir -p "$HOME/.local/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xvj -C "$HOME" bin/micromamba
  export PATH="$HOME/bin:$PATH"
fi
export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-$HOME/micromamba}"
eval "$(micromamba shell hook --shell bash)"

micromamba create -y -n "$ENVNAME" "python==$PYVER" pip
micromamba activate "$ENVNAME"
python -VV

# --- torch first, from the cu124 index: +cu124 is not on PyPI ---------------
python -m pip install --upgrade pip
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124

# --- then the pinned project set --------------------------------------------
python -m pip install -r runpod/requirements_pod.txt

echo
echo "=== do the versions match the local ones? exit code 1 if not ==="
python runpod/check_env.py runpod/pin_critical.txt
echo
echo "=== tests (run them, do not assume they pass) ==="
python -m pytest tests -q -o addopts="" 2>&1 | tail -15
echo
echo "next: tmux new -s run 'bash runpod/run_all.sh 2>&1 | tee runpod/run_all.log'"
echo "activate the env in every new shell:  micromamba activate $ENVNAME"
