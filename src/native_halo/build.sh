#!/usr/bin/env bash
# Build against the JAX and CUDA wheels used by this exact interpreter.
set -eo pipefail
backend=$1
src=$(cd "$(dirname "$0")" && pwd)
site=$("$LICOM_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
nvidia=$site/nvidia
cuda=$nvidia/cuda_runtime
opts=(-std=c++17 -O3 -fPIC -shared -I"$site/jaxlib/include" -I"$cuda/include"
      -I"$nvidia/cuda_nvcc/include" -I"$nvidia/cuda_cccl/include")
libs=(-L"$cuda/lib" "-Wl,-rpath,$cuda/lib" -l:libcudart.so.12)
case "$backend" in
    mpi)
        bridge=("$src/neighbor_ffi.cc")
        mpi_inc=$(mpicc --showme:incdirs)
        mpi_lib=$(mpicc --showme:libdirs)
        opts+=(-I"${mpi_inc%% *}")
        libs+=(-L"${mpi_lib%% *}" "-Wl,-rpath,${mpi_lib%% *}" -lmpi)
        ;;
    nccl)
        bridge=("$src/ffi.cc" "$src/neighbor_ffi.cc")
        opts+=(-I"$nvidia/nccl/include")
        libs+=(-L"$nvidia/nccl/lib" "-Wl,-rpath,$nvidia/nccl/lib" -l:libnccl.so.2)
        ;;
    *) echo "Expected mpi or nccl" >&2; exit 2 ;;
esac
output=$(mktemp "$src/.liblicom_${backend}.XXXXXX")
trap 'rm -f "$output"' EXIT
"${CXX:-g++}" "${opts[@]}" "${bridge[@]}" "$src/$backend.cc" "${libs[@]}" -o "$output"
chmod 755 "$output"
mv -f "$output" "$src/liblicom_$backend.so"
