#!/bin/bash -l
#SBATCH -p shared
#SBATCH -A mh0033
#SBATCH -J wet1536init
#SBATCH --ntasks=1
#SBATCH -c 64
#SBATCH --mem=210G
#SBATCH -t 00:35:00
#SBATCH -o init-%j.log
set -eo pipefail
module load gcc/11.2.0-gcc-11.2.0
export PYTHONPATH=${LICOM_SOURCE:-$PWD/../..}/src
export JAX_NUM_CPU_DEVICES=6 JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_cpu_max_isa=AVX
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LICOM_HALO_BACKEND=jax
date
"${LICOM_ENV:-/work/mh0033/m301344/licom}/.venv/bin/python" -Bu prepare.py
date
