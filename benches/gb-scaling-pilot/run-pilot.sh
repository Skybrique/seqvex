#!/usr/bin/env bash
set -euo pipefail
script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if ! python_path="$(command -v python3)"; then
  printf 'launcher_error=python3_not_found\n' >&2
  exit 4
fi
exec env -i LC_ALL=C LANG=C PATH=/usr/local/bin:/usr/bin:/bin \
  "$python_path" -I -B -S "$script_dir/pilot.py" "$@"
