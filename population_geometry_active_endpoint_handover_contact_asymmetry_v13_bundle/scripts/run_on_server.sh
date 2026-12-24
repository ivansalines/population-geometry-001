#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
(cd "$HERE" && sha256sum -c SOURCE_SHA256.txt)
exec "${PYTHON_BIN:-python3.13}" "$HERE/scripts/inspect_population_geometry_v13.py" "$@"
