// GPU-aware Open MPI transport for the packed halo buffers of one JAX device.
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <mpi-ext.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace {

MPI_Comm halo_comm = MPI_COMM_NULL;
int world_rank = -1;
int world_size = 0;
bool owns_mpi = false;
std::vector<MPI_Request> requests;
std::mutex communicator_mutex;
thread_local char error_message[MPI_MAX_ERROR_STRING + 128];

// All offsets count horizontal points; one point contains all its local components.
struct Segment {
    int peer;
    size_t offset;
    size_t count;
};

struct Packet {
    std::vector<int64_t> counts;
    std::vector<Segment> neighbors;
    size_t total = 0;
    size_t largest_neighbor = 0;
    size_t self_offset = 0;
};

struct Plan {
    Packet send, receive;
};

std::map<int, Plan> plans;

const char* set_packet(Packet& packet, const int64_t* counts) {
    packet.counts.assign(counts, counts + world_size);
    for (int peer = 0; peer < world_size; ++peer) {
        if (counts[peer] < 0) return "Negative neighbor count";
        size_t count = static_cast<size_t>(counts[peer]);
        if (count > std::numeric_limits<size_t>::max() - packet.total) {
            return "MPI neighbor offsets exceed the address space";
        }
        if (peer == world_rank) {
            packet.self_offset = packet.total;
        } else if (count != 0) {
            packet.neighbors.push_back({peer, packet.total, count});
            packet.largest_neighbor = std::max(packet.largest_neighbor, count);
        }
        packet.total += count;
    }
    return nullptr;
}

const char* mpi_error(const char* operation, int code) {
    char detail[MPI_MAX_ERROR_STRING];
    int length = 0;
    MPI_Error_string(code, detail, &length);
    std::snprintf(error_message, sizeof(error_message), "%s: %.*s", operation, length, detail);
    return error_message;
}

const char* cuda_error(const char* operation, cudaError_t code) {
    std::snprintf(error_message, sizeof(error_message), "%s: %s", operation,
                  cudaGetErrorString(code));
    return error_message;
}

// Once a peer has posted a transfer, returning its uncompleted XLA buffer
// to the caller is unsafe. Terminate the broken MPI job on a transport error.
const char* transfer_error(const char* operation, int code) {
    const char* message = mpi_error(operation, code);
    std::fprintf(stderr, "LICOM MPI halo rank %d: %s\n", world_rank, message);
    MPI_Abort(halo_comm, code);
    return message;
}

}  // namespace

extern "C" const char* licom_mpi_init(int mesh_rank, int peers) {
    std::lock_guard<std::mutex> lock(communicator_mutex);
    if (halo_comm != MPI_COMM_NULL) {
        return (mesh_rank == world_rank && peers == world_size)
            ? nullptr : "MPI halo is already initialized with a different layout";
    }
    int initialized = 0, finalized = 0, provided = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (finalized) return "MPI was already finalized in this process";

    int status;
    if (initialized) {
        status = MPI_Query_thread(&provided);
    } else {
        status = MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &provided);
        if (status == MPI_SUCCESS) owns_mpi = true;
    }
    if (status != MPI_SUCCESS) return "MPI initialization or thread query failed";

    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    int cuda_aware = 0;
#if defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
    cuda_aware = MPIX_Query_cuda_support();
#endif
    // Each rank must agree before any rank enters the communicator setup.
    int requirements[] = {world_rank == mesh_rank && world_size == peers,
                          provided == MPI_THREAD_MULTIPLE, cuda_aware};
    status = MPI_Allreduce(MPI_IN_PLACE, requirements, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (status != MPI_SUCCESS) return mpi_error("MPI_Allreduce during halo setup", status);
    if (!requirements[0]) return "MPI world must match the JAX mesh rank order and device count";
    if (!requirements[1]) return "MPI halo requires MPI_THREAD_MULTIPLE";
    if (!requirements[2]) return "Open MPI reports no CUDA device-buffer support";

    status = MPI_Comm_dup(MPI_COMM_WORLD, &halo_comm);
    if (status != MPI_SUCCESS) return mpi_error("MPI_Comm_dup", status);
    status = MPI_Comm_set_errhandler(halo_comm, MPI_ERRORS_RETURN);
    if (status != MPI_SUCCESS) return mpi_error("MPI_Comm_set_errhandler", status);
    requests.resize(2 * (world_size - 1));
    return nullptr;
}

// The mesh planner verifies reciprocal counts on the shared cubed-sphere topology.
extern "C" const char* licom_neighbor_plan(int plan_id, int peers,
                                           const int64_t* send_units, const int64_t* recv_units) {
    std::lock_guard<std::mutex> lock(communicator_mutex);
    if (halo_comm == MPI_COMM_NULL || peers != world_size) return "MPI neighbor layout mismatch";
    // Every MPI implementation provides tags 0..32767.
    if (plan_id < 0 || plan_id > 32767) return "Invalid MPI neighbor plan tag";
    if (!send_units || !recv_units) return "Missing MPI neighbor counts";
    if (send_units[world_rank] != recv_units[world_rank]) return "Local halo send/receive counts differ";
    auto found = plans.find(plan_id);
    if (found != plans.end()) {
        const Plan& old = found->second;
        if (std::equal(old.send.counts.begin(), old.send.counts.end(), send_units) &&
            std::equal(old.receive.counts.begin(), old.receive.counts.end(), recv_units)) {
            return nullptr;
        }
        return "MPI neighbor plan tag already names a different layout";
    }
    Plan plan;
    if (const char* error = set_packet(plan.send, send_units)) return error;
    if (const char* error = set_packet(plan.receive, recv_units)) return error;
    plans.emplace(plan_id, std::move(plan));
    return nullptr;
}

extern "C" const char* licom_neighbor_exchange(cudaStream_t stream, const void* src, void* dst,
                                               size_t unit_bytes, size_t send_capacity,
                                               size_t recv_capacity, int plan_id) {
    std::lock_guard<std::mutex> lock(communicator_mutex);
    auto found = plans.find(plan_id);
    if (halo_comm == MPI_COMM_NULL || found == plans.end()) return "Unknown MPI neighbor plan";
    const Packet& send = found->second.send;
    const Packet& receive = found->second.receive;
    if (send_capacity < send.total || recv_capacity < receive.total) return "MPI neighbor buffer too small";
    if (unit_bytes == 0) return nullptr;
    if (std::max(send_capacity, recv_capacity) > std::numeric_limits<size_t>::max() / unit_bytes) {
        return "MPI neighbor byte offsets exceed the address space";
    }
    if (std::max(send.largest_neighbor, receive.largest_neighbor) > INT_MAX / unit_bytes) {
        return "One neighbor message exceeds the MPI byte-count limit";
    }
    if ((send.total && !src) || (recv_capacity && !dst) || (send.total && src == dst)) {
        return "MPI neighbor input and output require separate valid device buffers";
    }
    auto* input = static_cast<const char*>(src);
    auto* output = static_cast<char*>(dst);
    const bool remote = !send.neighbors.empty() || !receive.neighbors.empty();
    if (remote) {
        // The slot producing src or previously using dst may still be active on
        // the JAX stream. MPI itself does not accept a CUDA producer stream.
        cudaError_t ready = cudaStreamSynchronize(stream);
        if (ready != cudaSuccess) return cuda_error("cudaStreamSynchronize", ready);
    }
    size_t local = static_cast<size_t>(send.counts[world_rank]);
    if (local != 0) {
        cudaError_t copied = cudaMemcpyAsync(output + receive.self_offset * unit_bytes,
                                             input + send.self_offset * unit_bytes,
                                             local * unit_bytes, cudaMemcpyDeviceToDevice, stream);
        if (copied != cudaSuccess) return cuda_error("cudaMemcpyAsync for local halo", copied);
    }
    if (receive.total < recv_capacity) {
        // Shard-local XLA shapes have a common capacity. Unused rows stay local.
        cudaError_t cleared = cudaMemsetAsync(output + receive.total * unit_bytes, 0,
                                              (recv_capacity - receive.total) * unit_bytes, stream);
        if (cleared != cudaSuccess) return cuda_error("cudaMemsetAsync for unused halo rows", cleared);
    }
    if (!remote) return nullptr;

    int posted = 0;
    for (const Segment& segment : receive.neighbors) {
        int status = MPI_Irecv(output + segment.offset * unit_bytes,
                               static_cast<int>(segment.count * unit_bytes), MPI_BYTE,
                               segment.peer, plan_id, halo_comm, &requests[posted++]);
        if (status != MPI_SUCCESS) return transfer_error("MPI_Irecv", status);
    }
    for (const Segment& segment : send.neighbors) {
        int status = MPI_Isend(input + segment.offset * unit_bytes,
                               static_cast<int>(segment.count * unit_bytes), MPI_BYTE,
                               segment.peer, plan_id, halo_comm, &requests[posted++]);
        if (status != MPI_SUCCESS) return transfer_error("MPI_Isend", status);
    }
    int status = MPI_Waitall(posted, requests.data(), MPI_STATUSES_IGNORE);
    if (status != MPI_SUCCESS) return transfer_error("MPI_Waitall", status);
    return nullptr;
}

extern "C" const char* licom_finalize() {
    std::lock_guard<std::mutex> lock(communicator_mutex);
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (finalized) return nullptr;
    if (halo_comm != MPI_COMM_NULL) {
        int status = MPI_Comm_free(&halo_comm);
        if (status != MPI_SUCCESS) return mpi_error("MPI_Comm_free", status);
    }
    if (owns_mpi) {
        owns_mpi = false;
        if (MPI_Finalize() != MPI_SUCCESS) return "MPI_Finalize failed";
    }
    plans.clear();
    requests.clear();
    return nullptr;
}
