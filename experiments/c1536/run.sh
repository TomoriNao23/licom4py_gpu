#!/bin/bash -l
#SBATCH --account=mh0033_gpu
#SBATCH --partition=gpu
#SBATCH --job-name=wet1536
#SBATCH --nodes=18
#SBATCH --ntasks=54
#SBATCH --ntasks-per-node=3
#SBATCH --cpus-per-task=14
#SBATCH --mem=144G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:a100_80:3
#SBATCH --output=wet1536-%j.log
set -eo pipefail
test -s "$1/init.json"
here=$PWD
base=${LICOM_ENV:-/work/mh0033/m301344/licom}
export LICOM_HALO_BACKEND=${TRANSPORT:-nccl} JAX_PLATFORMS=cuda JAX_ENABLE_X64=1
cd "$base"
export PATH=$base/.venv/bin:$PATH
source ./env.sh
cd "$here"
export PYTHONPATH=${LICOM_SOURCE:-$here/../..}/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JAX_COMPILATION_CACHE_DIR=$here/cache/$SLURM_JOB_ID XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
unset SLURM_TRES_PER_TASK LICOM_COORDINATOR_ADDRESS
if [[ -z ${SLURM_JOB_END_TIME:-} ]]; then
    end=$(scontrol show job -o "$SLURM_JOB_ID" | tr ' ' '\n' | sed -n 's/^EndTime=//p')
    SLURM_JOB_END_TIME=$(date -d "$end" +%s)
fi
export SLURM_JOB_END_TIME
test "$SLURM_JOB_END_TIME" -gt "$(date +%s)"
date
echo "$SLURM_JOB_NODELIST" "$@" "transport=$LICOM_HALO_BACKEND" "end=$SLURM_JOB_END_TIME"
common=(--mpi=none --exact --kill-on-bad-exit=1 --distribution=block:block -N 18 -c 14 --gres=gpu:a100_80:3)
srun "${common[@]}" -n 18 --ntasks-per-node=1 bash -c 'echo "$(hostname) $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"' > "drivers-$SLURM_JOB_ID.txt"
cat "drivers-$SLURM_JOB_ID.txt"
test "$(awk '{print $2}' "drivers-$SLURM_JOB_ID.txt" | sort -u | wc -l)" = 1
srun "${common[@]}" --resv-ports=1 -n 54 --ntasks-per-node=3 "$base/.venv/bin/python" -Bu run.py "$@"
date
