#!/usr/bin/env bash
# Submit from the repository root with the geometry in README.md.
#SBATCH --time=12:00:00
#SBATCH --job-name=str500-dv200
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f experiments/str500_dv200/run.py
case "${SLURM_NNODES}:${SLURM_NTASKS}" in
    1:3) per_node=3 ;;
    6:24) per_node=4 ;;
    *) echo "Use one node with 3 ranks or six nodes with 24 ranks" >&2; exit 2 ;;
esac
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda
export LICOM_HALO_BACKEND=${LICOM_HALO_BACKEND:-jax}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
    end=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^EndTime=//p')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
fi
export SLURM_JOB_END_TIME
test "$SLURM_JOB_END_TIME" -gt "$(date +%s)"
srun --kill-on-bad-exit=1 --distribution=block:block --mpi=none \
     -N "$SLURM_NNODES" -n "$SLURM_NTASKS" --ntasks-per-node="$per_node" \
     "${LICOM_PYTHON:-python}" -Bu -m experiments.str500_dv200.run "$@"
