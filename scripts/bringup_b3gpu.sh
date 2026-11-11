#!/bin/bash
# Bring-up of poc/b3gpu.py on a GPU: pass 1 under compute-sanitizer memcheck, pass 2 at full speed
# only if pass 1 is clean.  Settings (CUDA_HOME, POC_EXTRA_PATH, POC_PYTHON, COMPUTE_SANITIZER) come
# from the environment or local.env (see poc/config.py).
cd "$(dirname "$0")/.." || exit 1
[ -f local.env ] && set -a && . ./local.env && set +a
[ -n "$POC_EXTRA_PATH" ] && export PATH="$POC_EXTRA_PATH:$PATH"
export PYTHONWARNINGS=ignore
PY=${POC_PYTHON:-python}
SAN=${COMPUTE_SANITIZER:-compute-sanitizer}
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader
echo "== PASS 1 (compute-sanitizer memcheck)"
$SAN --tool memcheck --error-exitcode 9 "$PY" -m poc.b3gpu selftest
rc=$?; echo "== PASS 1 exit $rc"
[ $rc -ne 0 ] && exit $rc
echo "== PASS 2 (full speed)"
"$PY" -m poc.b3gpu selftest
rc=$?; echo "== PASS 2 exit $rc"; exit $rc
