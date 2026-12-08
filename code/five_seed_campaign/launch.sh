#!/usr/bin/env bash
# Explicit approval and qualification supplied externally. Executing through tmux is documented separately.
set -euo pipefail
umask 077
[[ $# == 6 ]] || { echo 'usage: launch.sh {preflight|launch|resume|status} RUN APPROVAL QUALIFICATION CPU_PYTHON ISAAC_PYTHON' >&2; exit 2; }
mode=$1 run=$2 approval=$3 qualification=$4 cpu=$5 isaac=$6
case "$mode" in preflight|launch|resume|status) ;; *) exit 2 ;; esac
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
setup=/root/autodl-tmp/era-setup-5.1
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONEXE PYTHONPATH PYTHONHOME
exec "$cpu" -B -u "$bundle/code/five_seed_campaign/campaign.py" "$mode" --bundle "$bundle" --run "$run" \
  --approval "$approval" --qualification "$qualification" --cpu-python "$cpu" --isaac-python "$isaac" --lock "$setup/validate.lock"
