// Thin typed-XLA bridge shared by the MPI and NCCL libraries.
#include <cuda_runtime_api.h>
#include <xla/ffi/api/ffi.h>

namespace ffi = xla::ffi;
extern "C" const char* licom_exchange(cudaStream_t, const void*, void*,
                                     size_t peer_bytes, int peers, int gather);

static ffi::Error exchange(cudaStream_t stream, ffi::AnyBuffer send,
                           ffi::Result<ffi::AnyBuffer> received,
                           int64_t peers, int64_t gather) {
    auto dims = received->dimensions();
    if (peers != 4 || (gather != 0 && gather != 1) || dims.size() == 0 ||
        dims[0] != peers || send.element_type() != received->element_type()) {
        return ffi::Error::InvalidArgument("Invalid LICOM four-way halo packet");
    }
    const size_t peer_bytes = received->size_bytes() / peers;
    if (send.size_bytes() != (gather ? peer_bytes : received->size_bytes())) {
        return ffi::Error::InvalidArgument("Halo packet sizes do not match");
    }
    const char* error = licom_exchange(stream, send.untyped_data(), received->untyped_data(),
                                       peer_bytes, static_cast<int>(peers), static_cast<int>(gather));
    return error ? ffi::Error::Internal(error) : ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(licom_halo_ffi, exchange,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                    .Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()
                    .Attr<int64_t>("peers").Attr<int64_t>("gather"));
