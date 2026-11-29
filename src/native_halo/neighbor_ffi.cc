// XLA uses dense local storage. The native transport uses the valid neighbor segments.
#include <cuda_runtime_api.h>
#include <xla/ffi/api/ffi.h>

namespace ffi = xla::ffi;
extern "C" const char* licom_neighbor_exchange(cudaStream_t, const void*, void*,
                                               size_t unit_bytes, size_t send_capacity,
                                               size_t recv_capacity, int plan_id);

static ffi::Error exchange(cudaStream_t stream, ffi::AnyBuffer send,
                           ffi::Result<ffi::AnyBuffer> recv, int64_t plan) {
    auto in = send.dimensions();
    auto out = recv->dimensions();
    if (in.size() == 0 || in.size() != out.size() || send.element_type() != recv->element_type() ||
        (plan != 0 && plan != 1)) {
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
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>().Attr<int64_t>("plan"));
