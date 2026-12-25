#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
(cd "$ROOT" && sha256sum -c SOURCE_SHA256.txt)
"$PYTHON_BIN" "$ROOT/scripts/test_v44.py"
OUT=""
ARGS=("$@")
for ((i=0;i<${#ARGS[@]};i++)); do
  if [[ ${ARGS[i]} == --out-dir ]]; then OUT=${ARGS[i+1]}; fi
done
if [[ -z $OUT ]]; then echo 'Use --out-dir DIRECTORY' >&2; exit 2; fi
"$PYTHON_BIN" "$ROOT/scripts/inspect_population_geometry_v44.py" "$@"
"$PYTHON_BIN" "$ROOT/scripts/plot_v44.py" --out-dir "$OUT"
(cd "$OUT" && sha256sum -c output_sha256.txt)
