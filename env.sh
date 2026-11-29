#!/usr/bin/env bash
# Source this file for interactive work. The Makefile uses --site for discovery.
licom_site_name() {
    local cluster=${SLURM_CLUSTER_NAME:-}
    if [[ -z ${LICOM_SITE:-} && -z $cluster ]]; then
        case ${HOSTNAME:-$(hostname)} in
            levante*|*.lvt.dkrz.de) cluster=levante ;;
            aiadmin5|aidcu[0-9]*)   cluster=cluster_login05 ;;
            *) cluster=$(scontrol show config 2>/dev/null | awk '$1 == "ClusterName" {print $3}') ;;
        esac
    fi
    case ${LICOM_SITE:-$cluster} in
        dkrz|levante)          echo dkrz ;;
        huan|cluster_login05)  echo huan ;;
        *) echo "Unknown LICOM site. Set LICOM_SITE=dkrz or LICOM_SITE=huan." >&2; return 1 ;;
    esac
}

licom_python_path() {
    if [[ -n ${LICOM_PYTHON:-} && $LICOM_PYTHON != "${LICOM_AUTO_PYTHON:-}" ]]; then
        command -v "$LICOM_PYTHON"
    elif [[ $LICOM_SITE == dkrz ]]; then
        local root
        root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return
        echo "${VENV_DIR:-$root/.venv}/bin/python"
    elif [[ ${JAX_PLATFORMS:-rocm} == cpu && -x $HOME/.conda/envs/jax_chtholly/bin/python ]]; then
        echo "$HOME/.conda/envs/jax_chtholly/bin/python"
    else
        echo "$HOME/jax_041/bin/python"
    fi
}

licom_activate() {
    LICOM_SITE=$(licom_site_name) || return
    export LICOM_SITE
    local python bindir
    python=$(licom_python_path) || return
    if [[ -z ${LICOM_PYTHON:-} || $LICOM_PYTHON == "${LICOM_AUTO_PYTHON:-}" ]]; then
        export LICOM_AUTO_PYTHON="$python"
    else
        unset LICOM_AUTO_PYTHON
    fi
    if [[ $LICOM_SITE == dkrz ]]; then
        export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda}"
        local halo_backend=${LICOM_HALO_BACKEND:-}
        if [[ -z $halo_backend ]]; then
            local root
            root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd) || return
            halo_backend=$("$python" "$root/scripts/read_namelist.py" --halo-backend \
                "${LICOM_NAMELIST:-$root/scripts/namelist}") || return
        fi
        if [[ $halo_backend == mpi ]]; then
            if ! type module >/dev/null 2>&1; then
                source /etc/profile || return
            fi
            module load openmpi/4.1.8-nvhpc-25.3 || return
            export OMPI_MCA_pml="${OMPI_MCA_pml:-ucx}"
            export OMPI_MCA_coll_hcoll_enable="${OMPI_MCA_coll_hcoll_enable:-0}"
            export UCX_MEMTYPE_CACHE="${UCX_MEMTYPE_CACHE:-n}"
            # These Levante layouts were timed with all four GPUs on each node.
            if (( ${SLURM_STEP_NUM_NODES:-1} > 1 )); then
                local halo_threshold=intra:auto,inter:1M
                case "$SLURM_STEP_NUM_NODES/${SLURM_STEP_NUM_TASKS:-0}" in
                    8/32) halo_threshold=1M ;;
                esac
                export UCX_RNDV_THRESH="${UCX_RNDV_THRESH:-$halo_threshold}"
            elif (( ${SLURM_STEP_NUM_NODES:-0} == 1 && ${SLURM_STEP_NUM_TASKS:-0} > 1 )); then
                # On Levante, intra-node GPU payloads can otherwise detour through an InfiniBand HCA.
                export UCX_TLS="${UCX_TLS-self,sm,cuda}"
            fi
        fi
    else
        export JAX_PLATFORMS="${JAX_PLATFORMS:-rocm}"
        if [[ $JAX_PLATFORMS == rocm && $python == "$HOME/jax_041/bin/"* ]]; then
            # The vendor PJRT can fail to update a HIP graph memset on the second dispatch.
            case " ${XLA_FLAGS:-} " in
                *" --xla_gpu_enable_command_buffer="*|*" --xla_gpu_graph_level="*) ;;
                *) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer=" ;;
            esac
        fi
        # The vendor JAX wheel links HIP libraries even when selecting CPU.
        if [[ $JAX_PLATFORMS == rocm || $python == "$HOME/jax_041/bin/"* ]]; then
            if ! type module >/dev/null 2>&1; then
                source /etc/profile || return
            fi
            module purge && module load compiler/gcc/13.1.0 && source /opt/dtk/env.sh || return
            export JAX_TRACEBACK_FILTERING="${JAX_TRACEBACK_FILTERING:-off}"
        fi
    fi

    if [[ ! -x $python ]]; then
        echo "Missing LICOM interpreter: $python" >&2
        return 1
    fi
    bindir=$(dirname "$python")
    if [[ -r $bindir/activate ]]; then
        source "$bindir/activate" || return
    else
        export PATH="$bindir:$PATH"
    fi
    export LICOM_PYTHON="$python" JAX_ENABLE_X64="${JAX_ENABLE_X64:-1}"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    case ${1:-} in
        --site) licom_site_name ;;
        --python) LICOM_SITE=$(licom_site_name) && licom_python_path ;;
        *) echo "Usage: source env.sh" >&2; exit 2 ;;
    esac
else
    licom_activate
fi
