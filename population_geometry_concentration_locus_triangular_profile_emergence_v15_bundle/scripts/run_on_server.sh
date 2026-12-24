#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
(cd "$HERE/.." && sha256sum -c SOURCE_SHA256.txt)
"${PYTHON_BIN:-python3}" "$HERE/inspect_population_geometry_v15.py" "$@"
