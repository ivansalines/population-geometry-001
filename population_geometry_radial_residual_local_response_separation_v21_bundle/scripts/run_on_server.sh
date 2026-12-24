#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
(cd "$HERE/.." && sha256sum -c SOURCE_SHA256.txt)
PYTHONDONTWRITEBYTECODE=1 "${PYTHON_BIN:-python3}" "$HERE/inspect_population_geometry_v21.py" "$@"
