#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
(cd "$ROOT" && sha256sum -c SOURCE_SHA256.txt)
exec "${PYTHON_BIN:-python3}" "$ROOT/scripts/inspect_population_geometry_v32.py" "$@"
