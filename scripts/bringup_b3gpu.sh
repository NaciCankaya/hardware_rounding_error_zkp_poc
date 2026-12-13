#!/bin/bash
# Bring-up of poc/b3gpu.py on a GPU (its self-tests: the hasher, the prefill stream, decode's batched trees):
# pass 1 under compute-sanitizer's memcheck, racecheck, synccheck and initcheck, pass 2 at full speed only
# if pass 1 is clean.  Settings (CUDA_HOME, POC_EXTRA_PATH, POC_PYTHON, COMPUTE_SANITIZER) come
# from the environment or local.env (see poc/config.py).
cd "$(dirname "$0")/.." || exit 1
[ -f local.env ] && set -a && . ./local.env && set +a
[ -n "$POC_EXTRA_PATH" ] && export PATH="$POC_EXTRA_PATH:$PATH"
export PYTHONWARNINGS=ignore
PY=${POC_PYTHON:-python}
SAN=${COMPUTE_SANITIZER:-compute-sanitizer}
nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader
for tool in memcheck racecheck synccheck initcheck; do
  echo "== PASS 1 (compute-sanitizer $tool)"
  $SAN --tool $tool --error-exitcode 9 "$PY" -m poc.b3gpu selftest
  rc=$?; echo "== PASS 1 $tool exit $rc"
  [ $rc -ne 0 ] && exit $rc
done
echo "== PASS 2 (full speed)"
"$PY" -m poc.b3gpu selftest
rc=$?; echo "== PASS 2 exit $rc"; exit $rc
