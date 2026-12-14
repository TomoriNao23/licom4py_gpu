#!/usr/bin/env bash
# 2026-12-14: use the active interpreter's JAX headers and its GPU runtime.
set -eo pipefail
backend=$1
src=$(cd "$(dirname "$0")" && pwd)
site=$("$LICOM_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
compiler=${CXX:-g++}
implementation="$src/$backend.cc"
opts=(-std=c++17 -O3 -fPIC -shared -I"$site/jaxlib/include")
if [[ $backend != rccl ]]; then
    nvidia=$site/nvidia
    cuda=$nvidia/cuda_runtime
    opts+=(-I"$cuda/include" -I"$nvidia/cuda_nvcc/include" -I"$nvidia/cuda_cccl/include")
    libs=(-L"$cuda/lib" "-Wl,-rpath,$cuda/lib" -l:libcudart.so.12)
fi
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
    rccl)
        # Host-only FFI. Use DTK headers and libraries from the same installation.
        dtk=${DTK_ROOT:-/opt/dtk}
        bridge=("$src/neighbor_ffi.cc")
        implementation="$src/nccl.cc"
        opts+=(-DLICOM_USE_RCCL -D__HIP_PLATFORM_AMD__ -I"$dtk/include" -I"$dtk/hip/include")
        libs=()
        for dir in "$dtk"/{lib,lib64,hip/lib,hip/lib64}; do
            if [[ -d $dir ]]; then
                libs+=(-L"$dir" "-Wl,-rpath,$dir")
            fi
        done
        libs+=(-lrccl -lamdhip64 -Wl,-z,defs)
        # Some DTK releases backport individual APIs without changing version macros.
        if printf '%s\n' '#include <hip/hip_runtime_api.h>' \
                'void probe(hipStream_t s, hipDevice_t* d) { hipStreamGetDevice(s, d); }' |
                "$compiler" "${opts[@]}" -x c++ -fsyntax-only - >/dev/null 2>&1; then
            opts+=(-DLICOM_HIP_STREAM_DEVICE)
        fi
        if printf '%s\n' '#if __has_include(<rccl/rccl.h>)' '#include <rccl/rccl.h>' \
                '#else' '#include <rccl.h>' '#endif' 'void probe(ncclComm_t c) { ncclCommFinalize(c); }' |
                "$compiler" "${opts[@]}" -x c++ -fsyntax-only - >/dev/null 2>&1; then
            opts+=(-DLICOM_RCCL_FINALIZE)
        fi
        echo "RCCL neighbor halo: DTK_ROOT=$dtk CXX=$compiler ${opts[*]}"
        ;;
    *) echo "Expected mpi, nccl or rccl" >&2; exit 2 ;;
esac
output=$(mktemp "$src/.liblicom_${backend}.XXXXXX")
trap 'rm -f "$output"' EXIT
"$compiler" "${opts[@]}" "${bridge[@]}" "$implementation" "${libs[@]}" -o "$output"
chmod 755 "$output"
mv -f "$output" "$src/liblicom_$backend.so"
