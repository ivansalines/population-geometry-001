#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON_BIN:-python3}
OUT=population_geometry_v45
ARGS=("$@")
for ((i=0;i<${#ARGS[@]};i++)); do
  if [[ ${ARGS[i]} == --out-dir ]]; then OUT=${ARGS[i+1]}; fi
done
(cd "$ROOT" && sha256sum -c SOURCE_SHA256.txt)
"$PY" "$ROOT/scripts/test_v45.py"
"$PY" "$ROOT/scripts/inspect_population_geometry_v45.py" --out-dir "$OUT" "${ARGS[@]}"
"$PY" "$ROOT/scripts/finalize_v45.py" "$OUT"
(cd "$OUT" && sha256sum -c output_sha256.txt)
