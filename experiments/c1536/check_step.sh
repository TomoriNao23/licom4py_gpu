#!/bin/bash -l
#SBATCH -p shared
#SBATCH -A mh0033
#SBATCH -J wet3x3check
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 00:12:00
#SBATCH -o check-step-%j.log
set -eo pipefail
module load gcc/11.2.0-gcc-11.2.0
export PYTHONPATH=${LICOM_SOURCE:-$PWD/../..}/src
export C192_ROOT=${C192_ROOT:-/work/mh0033/m301344/licom4_c192}
export JAX_NUM_CPU_DEVICES=54 JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_max_isa=AVX
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LICOM_HALO_BACKEND=jax
date
sha256sum check_step.py bridge.py shards.py settings.py "$PYTHONPATH/licom/ocean_model.py" \
    "$PYTHONPATH/licom/duogrid/viscosity_metrics.py"
"${LICOM_ENV:-/work/mh0033/m301344/licom}/.venv/bin/python" -Bu check_step.py
date
