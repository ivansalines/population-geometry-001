#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
(cd "$ROOT" && sha256sum -c SOURCE_SHA256.txt)
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
"${PYTHON_BIN:-python3}" "$ROOT/scripts/inspect_population_geometry_v46.py" "$@"
