#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c SOURCE_SHA256.txt
cd - >/dev/null
HERE="$(cd "$(dirname "$0")" && pwd)"
"${PYTHON_BIN:-python3}" "$HERE/inspect_population_geometry_v14.py" "$@"
