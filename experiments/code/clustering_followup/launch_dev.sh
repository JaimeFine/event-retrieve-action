#!/usr/bin/env bash
set -euo pipefail
umask 077
setup=${ERA_SETUP:-/root/autodl-tmp/era-setup-5.1}
isaac=${ISAAC_ROOT:-$setup/isaac-sim-5.1.0}
bundle=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
archive=${ERA_ARCHIVE:-$bundle/evidence_archive/2026-11-24-local-v1/era-baseline.zip}
runs=${ERA_CLUSTER_RUNS:-/root/autodl-tmp/era-cluster-dev-runs}
export LD_LIBRARY_PATH="$setup/deps/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$setup/deps/nvidia-egl-icd.json" VK_DRIVER_FILES="$setup/deps/nvidia-egl-icd.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
unset PYTHONEXE PYTHONHOME PYTHONPATH
mkdir -p "$runs"
exec 9>"$setup/validate.lock"
flock -n 9 || { echo 'Shared development GPU lock in use' >&2; exit 1; }
cd "$isaac"
exec "$isaac/python.sh" -B "$bundle/code/clustering_followup/development.py" \
    --isaac-python "$isaac/python.sh" --archive "$archive" --run-root "$runs" \
    --run-id "cluster-medium-7241100-$(date -u +%Y%m%dT%H%M%S%NZ)"
