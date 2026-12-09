#!/usr/bin/env bash
set -euo pipefail
umask 077
setup=/root/autodl-tmp/era-setup-5.1
isaac=$setup/isaac-sim-5.1.0
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONEXE PYTHONHOME PYTHONPATH
cd "$isaac"
if [[ ${1-} == run ]]; then
    exec 9>>"$setup/validate.lock"
    flock -n 9 || { echo 'Shared GPU lock in use' >&2; exit 1; }
fi
exec "$isaac/python.sh" -B "$here/scored.py" "$@" --setup "$setup"
