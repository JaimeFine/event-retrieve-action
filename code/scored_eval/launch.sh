#!/usr/bin/env bash
set -Eeuo pipefail
umask 077
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
setup=/root/autodl-tmp/era-setup-5.1
isaac_root=$setup/isaac-sim-5.1.0
runs=/root/autodl-tmp/era-scored-runs
run_id=${1:?supply approved run ID}
approval=${2:?supply author approval file}
shift 2
[[ $run_id =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$ ]]
[[ -f $approval ]]
mkdir -p -- "$runs"
launcher=$(mktemp "$runs/$run_id.launcher.XXXXXXXX.log")
printf '%s\n' "$launcher"
exec >>"$launcher" 2>&1
trap 'rc=$?; printf "%s exit=%s\n" "$(date -Is)" "$rc"' EXIT
export TZ=Asia/Shanghai PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
unset PYTHONEXE PYTHONHOME PYTHONPATH
exec 9>"$setup/validate.lock"
flock -n 9
cd -- "$isaac_root"
"$isaac_root/python.sh" -B "$bundle/code/scored_eval/runner.py" run \
    --manifest "$bundle/code/scored_eval/manifest.candidate.json" \
    --approval "$approval" --isaac-python "$isaac_root/python.sh" \
    --run-root "$runs" --run-id "$run_id" "$@"
