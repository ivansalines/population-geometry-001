#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
cd "$ROOT"
sha256sum -c SOURCE_SHA256.txt
cd - >/dev/null
OUT=""
ARGS=("$@")
for ((i=0;i<${#ARGS[@]};i++)); do
    if [[ "${ARGS[i]}" == "--out-dir" ]]; then OUT="${ARGS[i+1]}"; fi
done
[[ -n "$OUT" ]] || { echo "Required: --out-dir PATH" >&2; exit 2; }
"$PYTHON_BIN" "$ROOT/scripts/inspect_population_geometry_v52.py" "$@"
"$PYTHON_BIN" "$ROOT/scripts/finalize_v52.py" "$OUT"
(cd "$OUT" && sha256sum -c output_sha256.txt)
