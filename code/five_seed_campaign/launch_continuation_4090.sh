#!/usr/bin/env bash
set -euo pipefail
umask 077
export TZ=Europe/Madrid
setup=/root/autodl-tmp/era-setup-5.1
isaac=$setup/isaac-sim-5.1.0/python.sh
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONEXE PYTHONPATH PYTHONHOME
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
mode=${1:?expected qualify, inspect, preflight, launch, or resume}
shift
case "$mode" in
  qualify) exec timeout --kill-after=20s 2100s "$isaac" -B -u "$scripts/qualify_continuation_4090.py" "$@" ;;
  inspect|preflight|launch|resume) exec "$isaac" -B -u "$scripts/run_continuation_4090.py" "$mode" "$@" ;;
  *) exit 2 ;;
esac
