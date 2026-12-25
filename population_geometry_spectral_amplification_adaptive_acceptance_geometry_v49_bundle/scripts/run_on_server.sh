#!/usr/bin/env bash
set -euo pipefail
B=$(cd "$(dirname "$0")/.." && pwd)
(cd "$B" && sha256sum -c SOURCE_SHA256.txt)
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN:-python3}" "$B/scripts/inspect_population_geometry_v49.py" "$@"
