#!/usr/bin/env bash
# x86_64 Linux. Run on the intended Isaac host (or an ABI-compatible host).
set -Eeuo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
work=${1:?supply a new absolute build directory}
horizon=${2:-10}
weight=${3:-0.1}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 && $work == /* ]]
[[ $horizon =~ ^(10|20|40)$ && $weight =~ ^0\.[12]$ ]]
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
mkdir -- "$work"
mkdir -- "$work/tmp" "$work/cache" "$work/config"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" MPLCONFIGDIR="$work/config"
source="$work/acados"
git clone --depth 1 --branch v0.6.1 https://github.com/acados/acados.git "$source"
[[ $(git -C "$source" rev-parse HEAD) == de42a54bf31d95bcea907ebc280b6ec678c7bd36 ]]
git -C "$source" submodule update --init --depth 1 external/blasfeo external/hpipm
curl -fLsS --connect-timeout 15 --max-time 120 \
  https://github.com/acados/tera_renderer/releases/download/v0.2.1/t_renderer-v0.2.1-linux-amd64 \
  -o "$work/t_renderer"
chmod u+x "$work/t_renderer"
[[ $("$work/t_renderer" --version) == 't_renderer 0.2.1' ]]
"${ERA_NMPC_BUILD_PYTHON:-python3}" -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip --disable-pip-version-check install --no-cache-dir -r "$here/requirements-build.txt"
cmake -S "$source" -B "$work/core-build" -G 'Unix Makefiles' \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF -DBLASFEO_TARGET=GENERIC -DHPIPM_TARGET=GENERIC \
  -DACADOS_WITH_OPENMP=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$work/core" \
  > "$work/core-build.log" 2>&1
cmake --build "$work/core-build" --target install --parallel 2 >> "$work/core-build.log" 2>&1
cp -- "$source/lib/link_libs.json" "$source/lib/git_commit_hash" "$work/core/lib/"
"$python" -B "$here/build_native.py" --source "$source" --core "$work/core" \
  --renderer "$work/t_renderer" --out "$work/artifact" --horizon "$horizon" --weight "$weight"
read -r build_sha _ < <(sha256sum "$work/artifact/build.json")
"$python" -B "$here/verify_native.py" --artifact "$work/artifact" --build-sha256 "$build_sha" \
  --horizon "$horizon" --weight "$weight" --out "$work/cpu-verify"
printf 'Verified build manifest %s\n' "$build_sha"
