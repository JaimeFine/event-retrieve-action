#!/usr/bin/env bash
set -euo pipefail
umask 077
export TZ=Europe/Madrid
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
setup=/root/autodl-tmp/era-setup-5.1
isaac=$setup/isaac-sim-5.1.0/python.sh
export ERA_QUAL_PY=$isaac
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONEXE PYTHONPATH PYTHONHOME
lock=$setup/validate.lock
[[ $# == 1 && -x $isaac && -f $lock && ! -L $lock && -f ${isaac%/*}/VERSION ]]
[[ $(df -B1 --output=avail /root/autodl-tmp | tail -1) -ge 25769803776 ]]
exec 9<>"$lock"
flock -n 9
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 5090 D' ]]
for i in 1 2 3; do
  [[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) ]]
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
  sleep 1
done
exec timeout --kill-after=10s 1200s "$isaac" -B -u "$bundle/code/five_seed_campaign/qualify_5090d.py" "$bundle" "$1" "$isaac" "${isaac%/*}/VERSION"
