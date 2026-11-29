"""Set up JAX from a homogeneous Slurm step before the model touches a device."""

import os
import socket
import subprocess

import jax


def _coordinator():
    address = os.environ.get("LICOM_COORDINATOR_ADDRESS")
    if address:
        return address
    nodelist = os.environ.get("SLURM_STEP_NODELIST") or os.environ["SLURM_JOB_NODELIST"]
    hosts = subprocess.check_output(["scontrol", "show", "hostnames", nodelist], text=True)
    # The launcher uses block placement, so the first host owns task 0.
    reserved = os.environ.get("SLURM_STEP_RESV_PORTS")
    if reserved:
        # A Slurm port list can contain both single ports and inclusive ranges.
        port = int(reserved.split(",", 1)[0].split("-", 1)[0])
    else:
        step = os.environ.get("SLURM_STEP_ID", "0")
        step_number = int(step) if step.isdecimal() else 0
        port = 20000 + (int(os.environ["SLURM_JOB_ID"]) + 127 * step_number) % 30000
    return f"{hosts.splitlines()[0]}:{port}"


def _local_device_ids(local_rank, per_rank, per_node):
    # ROCm and CUDA re-index devices after applying the scheduler's mask.
    # Slurm may give each task either its own mask or the whole node's mask.
    masks = {
        key: os.environ[key]
        for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        if key in os.environ
    }
    sizes = [len([v for v in mask.split(",") if v.strip()]) for mask in masks.values()]
    first = local_rank * per_rank
    if sizes:
        visible = min(sizes)
        if visible == per_rank:
            first = 0
        elif visible < per_node:
            raise RuntimeError(f"Cannot assign {per_rank} devices per task with masks {masks}")
    return list(range(first, first + per_rank)), masks


def _bind_rocm_devices(ids, masks):
    """Restrict HIP before PJRT opens the backend and return its new local ordinals."""
    hip = masks.get("HIP_VISIBLE_DEVICES") or masks.get("CUDA_VISIBLE_DEVICES")
    rocr = masks.get("ROCR_VISIBLE_DEVICES")
    # Huan supplies identical outer and inner masks. HIP numbers from zero inside
    # ROCR's allowed set. A distinct inner mask already indexes that outer set.
    devices = ids if not hip or hip == rocr else [hip.split(",")[i] for i in ids]
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(device) for device in devices)
    return list(range(len(ids)))


def initialize(namelist):
    """Return True if this entry point started the JAX distributed runtime."""
    rank_text = os.environ.get("SLURM_PROCID")
    if rank_text is None:
        if namelist.process != 1:
            raise RuntimeError(f"process={namelist.process} requires a matching srun step")
        return False

    rank = int(rank_text)
    tasks = int(os.environ.get("SLURM_STEP_NUM_TASKS") or os.environ["SLURM_NTASKS"])
    nodes = int(os.environ.get("SLURM_STEP_NUM_NODES") or os.environ["SLURM_NNODES"])
    if (nodes, tasks) != (namelist.node, namelist.process):
        raise RuntimeError(
            f"Slurm step has {nodes} node(s), {tasks} task(s); "
            f"namelist requests node={namelist.node}, process={namelist.process}"
        )
    if tasks == 1:
        return False

    per_rank = namelist.pdev * namelist.px * namelist.py // tasks
    local_rank = int(os.environ["SLURM_LOCALID"])
    if not 0 <= rank < tasks or not 0 <= local_rank < tasks // nodes:
        raise RuntimeError(f"Unexpected Slurm rank {rank} or local rank {local_rank} for {tasks} tasks on {nodes} nodes")
    if os.environ.get("JAX_PLATFORMS") == "cpu":
        # The CPU launcher supplies this many logical devices to each process.
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
        ids, masks = list(range(per_rank)), {}
        expected_platforms = ("cpu",)
    else:
        ids, masks = _local_device_ids(local_rank, per_rank, per_rank * (tasks // nodes))
        if os.environ.get("JAX_PLATFORMS") == "rocm":
            ids = _bind_rocm_devices(ids, masks)
            masks["HIP_VISIBLE_DEVICES"] = os.environ["HIP_VISIBLE_DEVICES"]
        expected_platforms = ("gpu", "rocm", "cuda")
    jax.distributed.initialize(
        coordinator_address=_coordinator(), num_processes=tasks, process_id=rank,
        local_device_ids=ids,
    )
    local = jax.local_devices()
    if (jax.process_count(), jax.process_index(), len(local)) != (tasks, rank, per_rank):
        raise RuntimeError(f"JAX layout mismatch: rank={jax.process_index()}/{jax.process_count()}, local={local}")
    if any(d.platform not in expected_platforms for d in local):
        raise RuntimeError(f"Slurm task {rank} expected backend {expected_platforms}, got {local}")
    print(f"Slurm task {rank}/{tasks}, host={socket.gethostname()}, local_rank={local_rank}, "
          f"masks={masks}, selected_local_ids={ids}, JAX devices={local}", flush=True)
    return True
