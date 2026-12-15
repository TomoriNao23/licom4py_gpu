// 2026-12-15: count remote submissions for each plan, including intra-face x/y strips.
// 2026-12-14: use the same neighbor plan and byte offsets for NCCL and RCCL.
// Collective rank is the position in the model mesh, independent of device ordinal.
#include <atomic>
#ifdef LICOM_USE_RCCL
#include <hip/hip_runtime_api.h>
#if __has_include(<rccl/rccl.h>)
#include <rccl/rccl.h>
#else
#include <rccl.h>
#endif
#else
#include <cuda_runtime_api.h>
#include <nccl.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <cstddef>
#include <cstring>
#include <vector>

namespace {

#ifdef LICOM_USE_RCCL
using NeighborStream = hipStream_t;
constexpr auto device_count = hipGetDeviceCount;
constexpr auto current_device = hipGetDevice;
constexpr auto set_device = hipSetDevice;
constexpr auto copy_async = hipMemcpyAsync;
constexpr auto device_to_device = hipMemcpyDeviceToDevice;
constexpr auto zero_async = hipMemsetAsync;

const char* gpu_error(hipError_t result) {
  return result == hipSuccess ? nullptr : hipGetErrorString(result);
}

// Each PJRT worker can enter a different stream. Its current HIP device need
// not identify the stream owner. Older DTK versions expose the buffer owner.
const char* stream_device(NeighborStream stream, const void* buffer, int* device) {
#ifdef LICOM_HIP_STREAM_DEVICE
  hipDevice_t owner{};
  if (auto err = gpu_error(hipStreamGetDevice(stream, &owner))) return err;
  *device = static_cast<int>(owner);
#else
  if (!buffer) return "Missing HIP buffer for device lookup";
  hipPointerAttribute_t attributes{};
  if (auto err = gpu_error(hipPointerGetAttributes(&attributes, buffer))) return err;
  *device = attributes.device;
#endif
  return nullptr;
}

constexpr int kNeighborPlanCount = 2;
#else
// 0/1 carry halo and boundary packets. 2/3 carry same-face x/y strips.
constexpr int kNeighborPlanCount = 4;
using NeighborStream = cudaStream_t;
constexpr auto device_count = cudaGetDeviceCount;
constexpr auto current_device = cudaGetDevice;
constexpr auto set_device = cudaSetDevice;
constexpr auto copy_async = cudaMemcpyAsync;
constexpr auto device_to_device = cudaMemcpyDeviceToDevice;
constexpr auto zero_async = cudaMemsetAsync;

const char* gpu_error(cudaError_t result) {
  return result == cudaSuccess ? nullptr : cudaGetErrorString(result);
}

const char* stream_device(NeighborStream stream, const void*, int* device) {
  return gpu_error(cudaStreamGetDevice(stream, device));
}
#endif

std::vector<ncclComm_t> communicators;
int world_size = 0;

struct Transfer {
  int peer;
  size_t send_offset, recv_offset, send_count, recv_count;
};

struct NeighborPlan {
  std::vector<Transfer> remote;
  Transfer local{};
  size_t total_send = 0, total_recv = 0;
};

// Mutable only during setup and collective shutdown, outside JAX execution.
std::vector<int> mesh_rank_for_device;
std::vector<std::array<std::optional<NeighborPlan>, kNeighborPlanCount>> neighbor_plans;
// One successful nonempty remote group per local rank and plan. Read after
// blocking on model outputs. Local copies and zero padding are excluded.
std::atomic<uint64_t> neighbor_calls[kNeighborPlanCount]{};

const char* nccl_error(ncclResult_t result) {
  return result == ncclSuccess ? nullptr : ncclGetErrorString(result);
}

void abort_communicators(std::vector<ncclComm_t>& handles) {
  for (auto comm : handles) {
    if (comm != nullptr) ncclCommAbort(comm);
  }
}

}  // namespace

#ifdef LICOM_USE_RCCL
extern "C" uint64_t licom_rccl_calls(int plan) {
#else
extern "C" uint64_t licom_nccl_calls(int plan) {
#endif
  if (plan < 0 || plan >= kNeighborPlanCount) return 0;
  return neighbor_calls[plan].load(std::memory_order_relaxed);
}

extern "C" const char* licom_nccl_id(void* buffer) {
  static_assert(sizeof(ncclUniqueId) == 128, "Check Python bootstrap buffer size");
  if (!buffer) return "Missing NCCL unique ID buffer";
  ncclUniqueId id;
  if (auto err = nccl_error(ncclGetUniqueId(&id))) return err;
  std::memcpy(buffer, &id, sizeof(id));
  return nullptr;
}

// Called once on the main thread, before any FFI invocation in this process.
// Grouped initialization also supports a single process driving several GPUs.
extern "C" const char* licom_nccl_init(const void* uid, int peers, int nlocal,
                                       const int* ordinals, const int* ranks) {
  if (!communicators.empty()) return "NCCL communicator already initialized";
  if (!uid || !ordinals || !ranks || nlocal <= 0 || nlocal > peers) {
    return "Invalid NCCL initialization arguments";
  }
  int ndevices, previous_device;
  if (auto err = gpu_error(device_count(&ndevices))) return err;
  if (auto err = gpu_error(current_device(&previous_device))) return err;
  for (int i = 0; i < nlocal; ++i) {
    if (ordinals[i] < 0 || ordinals[i] >= ndevices ||
        ranks[i] < 0 || ranks[i] >= peers ||
        std::find(ordinals, ordinals + i, ordinals[i]) != ordinals + i ||
        std::find(ranks, ranks + i, ranks[i]) != ranks + i) {
      return "Invalid or repeated local device ordinal or mesh rank";
    }
  }
  ncclUniqueId id;
  std::memcpy(&id, uid, sizeof(id));
  std::vector<ncclComm_t> handles(ndevices, nullptr);
  if (auto err = nccl_error(ncclGroupStart())) return err;
  const char* error = nullptr;
  for (int i = 0; i < nlocal; ++i) {
    const int device = ordinals[i];
    error = gpu_error(set_device(device));
    if (error) break;
    error = nccl_error(ncclCommInitRank(&handles[device], peers, id, ranks[i]));
    if (error) break;
  }
  const char* group_error = nccl_error(ncclGroupEnd());
  const char* restore_error = gpu_error(set_device(previous_device));
  if (!error) error = group_error;
  if (!error) error = restore_error;
  if (error) {
    abort_communicators(handles);
    return error;
  }
  mesh_rank_for_device.assign(ndevices, -1);
  neighbor_plans.resize(ndevices);
  for (int i = 0; i < nlocal; ++i) mesh_rank_for_device[ordinals[i]] = ranks[i];
  communicators.swap(handles);
  world_size = peers;
  for (auto& calls : neighbor_calls) calls.store(0, std::memory_order_relaxed);
  return nullptr;
}

#ifndef LICOM_USE_RCCL
// The fixed four-quadrant CUDA transport is not used by whole ocean faces.
extern "C" const char* licom_exchange(cudaStream_t stream, const void* src,
                                      void* dst, size_t peer_bytes, int peers,
                                      int gather) {
  if (peers != world_size || peers < 1) return "NCCL communicator size mismatch";
  int device;
  if (auto err = gpu_error(cudaStreamGetDevice(stream, &device))) return err;
  if (device < 0 || device >= static_cast<int>(communicators.size()) ||
      !communicators[device]) {
    return "No NCCL communicator for this XLA stream's device";
  }
  ncclComm_t comm = communicators[device];
  if (gather) {
    return nccl_error(ncclAllGather(src, dst, peer_bytes, ncclUint8, comm, stream));
  }
  return nccl_error(ncclAlltoAll(src, dst, peer_bytes, ncclUint8, comm, stream));
}
#endif

// All counts and offsets are horizontal points; scalar and batched fields share a plan.
extern "C" const char* licom_nccl_neighbor_plan(int plan_id, int rank, int peers,
                                               const int64_t* send, const int64_t* recv) {
  if (plan_id < 0 || plan_id >= kNeighborPlanCount || peers != world_size || rank < 0 ||
      rank >= peers || !send || !recv) {
    return "Invalid NCCL neighbor plan arguments";
  }
  auto found = std::find(mesh_rank_for_device.begin(), mesh_rank_for_device.end(), rank);
  if (found == mesh_rank_for_device.end()) return "The NCCL plan rank is not local";
  auto& slot = neighbor_plans[found - mesh_rank_for_device.begin()][plan_id];
  if (slot) return "NCCL neighbor plan is already registered";

  NeighborPlan plan;
  for (int peer = 0; peer < peers; ++peer) {
    if (send[peer] < 0 || recv[peer] < 0) return "Negative neighbor count";
    const size_t s = static_cast<size_t>(send[peer]), r = static_cast<size_t>(recv[peer]);
    if (s > std::numeric_limits<size_t>::max() - plan.total_send ||
        r > std::numeric_limits<size_t>::max() - plan.total_recv) {
      return "NCCL neighbor offsets exceed the address space";
    }
    Transfer segment{peer, plan.total_send, plan.total_recv, s, r};
    if (peer == rank) {
      if (s != r) return "NCCL local halo sizes disagree";
      plan.local = segment;
    } else if (s != 0 || r != 0) {
      plan.remote.push_back(segment);
    }
    plan.total_send += s;
    plan.total_recv += r;
  }
  slot.emplace(std::move(plan));
  return nullptr;
}

extern "C" const char* licom_neighbor_exchange(NeighborStream stream, const void* src, void* dst,
                                               size_t unit_bytes, size_t send_capacity,
                                               size_t recv_capacity, int plan_id) {
  int device;
  if (auto err = stream_device(stream, src ? src : dst, &device)) return err;
  if (device < 0 || device >= static_cast<int>(neighbor_plans.size()) ||
      plan_id < 0 || plan_id >= kNeighborPlanCount || !neighbor_plans[device][plan_id]) {
    return "No NCCL neighbor plan for this XLA stream";
  }
  const auto& plan = *neighbor_plans[device][plan_id];
  if (plan.total_send > send_capacity || plan.total_recv > recv_capacity) {
    return "NCCL neighbor buffer too small";
  }
  if (unit_bytes == 0) return nullptr;
  if (std::max(send_capacity, recv_capacity) > std::numeric_limits<size_t>::max() / unit_bytes ||
      (plan.total_send && (!src || src == dst)) || (recv_capacity && !dst)) {
    return "Invalid NCCL neighbor buffers";
  }
  const char* input = static_cast<const char*>(src);
  char* output = static_cast<char*>(dst);
  const Transfer& local = plan.local;
  if (local.send_count) {
    if (auto err = gpu_error(copy_async(output + local.recv_offset * unit_bytes,
                                        input + local.send_offset * unit_bytes,
                                        local.send_count * unit_bytes,
                                        device_to_device, stream))) return err;
  }
  // All ranks use the same XLA result shape. Nothing in the tail is sent.
  if (recv_capacity > plan.total_recv) {
    if (auto err = gpu_error(zero_async(output + plan.total_recv * unit_bytes, 0,
                                        (recv_capacity - plan.total_recv) * unit_bytes,
                                        stream))) return err;
  }
  if (plan.remote.empty()) return nullptr;

  // Both directions must progress together. Each rank uses its own communicator
  // and the XLA producer/consumer stream, with no process-wide lock or host wait.
  if (auto err = nccl_error(ncclGroupStart())) return err;
  const ncclComm_t comm = communicators[device];
  ncclResult_t status = ncclSuccess;
  for (const Transfer& seg : plan.remote) {
    if (seg.recv_count) {
      status = ncclRecv(output + seg.recv_offset * unit_bytes, seg.recv_count * unit_bytes,
                        ncclUint8, seg.peer, comm, stream);
      if (status != ncclSuccess) break;
    }
    if (seg.send_count) {
      status = ncclSend(input + seg.send_offset * unit_bytes, seg.send_count * unit_bytes,
                        ncclUint8, seg.peer, comm, stream);
      if (status != ncclSuccess) break;
    }
  }
  ncclResult_t end = ncclGroupEnd();
  if (status == ncclSuccess && end == ncclSuccess) {
    neighbor_calls[plan_id].fetch_add(1, std::memory_order_relaxed);
  }
  return nccl_error(status != ncclSuccess ? status : end);
}

// Call collectively on all processes after outstanding JAX work has completed.
extern "C" const char* licom_finalize() {
  if (communicators.empty()) return nullptr;
  const char* error = nullptr;
#if !defined(LICOM_USE_RCCL) || defined(LICOM_RCCL_FINALIZE)
  if (auto err = nccl_error(ncclGroupStart())) return err;
  for (auto comm : communicators) {
    if (!comm) continue;
    auto status = nccl_error(ncclCommFinalize(comm));
    if (!error) error = status;
  }
  auto group_error = nccl_error(ncclGroupEnd());
  if (!error) error = group_error;
#endif
  if (error) {
    abort_communicators(communicators);
  } else {
    for (auto comm : communicators) {
      if (!comm) continue;
      auto status = nccl_error(ncclCommDestroy(comm));
      if (!error) error = status;
    }
  }
  communicators.clear();
  neighbor_plans.clear();
  mesh_rank_for_device.clear();
  world_size = 0;
  return error;
}
