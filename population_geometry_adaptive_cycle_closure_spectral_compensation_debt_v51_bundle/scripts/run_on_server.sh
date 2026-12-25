#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c SOURCE_SHA256.txt
cd - >/dev/null
exec "${PYTHON_BIN:-python3}" "$(dirname "$0")/inspect_population_geometry_v51.py" "$@"
