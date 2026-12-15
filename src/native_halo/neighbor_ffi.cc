// 2026-12-15: let the CUDA transport exchange same-face strips on plans 2 and 3.
// XLA uses dense local storage. The native transport uses the valid neighbor segments.
#ifdef LICOM_USE_RCCL
#include <hip/hip_runtime_api.h>
using NeighborStream = hipStream_t;
constexpr int kPlanLimit = 2;
#else
#include <cuda_runtime_api.h>
using NeighborStream = cudaStream_t;
constexpr int kPlanLimit = 4;
#endif
#include <xla/ffi/api/ffi.h>

namespace ffi = xla::ffi;
extern "C" const char* licom_neighbor_exchange(NeighborStream, const void*, void*,
                                               size_t unit_bytes, size_t send_capacity,
                                               size_t recv_capacity, int plan_id);

static ffi::Error exchange(NeighborStream stream, ffi::AnyBuffer send,
                           ffi::Result<ffi::AnyBuffer> recv, int64_t plan) {
    auto in = send.dimensions();
    auto out = recv->dimensions();
    if (in.size() == 0 || in.size() != out.size() || send.element_type() != recv->element_type() ||
        plan < 0 || plan >= kPlanLimit) {
        return ffi::Error::InvalidArgument("Invalid neighbor packet");
    }
    size_t unit_bytes = ffi::ByteWidth(send.element_type());
    for (size_t axis = 1; axis < in.size(); ++axis) {
        if (in[axis] != out[axis]) return ffi::Error::InvalidArgument("Neighbor component counts differ");
        unit_bytes *= in[axis];
    }
    const char* error = licom_neighbor_exchange(stream, send.untyped_data(), recv->untyped_data(),
                                                unit_bytes, in[0], out[0], static_cast<int>(plan));
    return error ? ffi::Error::Internal(error) : ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(licom_neighbor_ffi, exchange,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<NeighborStream>>()
                    .Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("plan"));
