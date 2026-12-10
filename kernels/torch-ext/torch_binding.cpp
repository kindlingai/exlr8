#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("decode(Tensor! out, Tensor codes, int k2, int codebook) -> ()");
  ops.def("matvec(Tensor! out, Tensor x, Tensor codes, int k2, int codebook) -> ()");
  ops.def("had128(Tensor! out, Tensor x, Tensor? pre, Tensor? post) -> ()");
#if defined(CUDA_KERNEL) || defined(ROCM_KERNEL)
  ops.impl("decode", torch::kCUDA, &decode);
  ops.impl("matvec", torch::kCUDA, &matvec);
  ops.impl("had128", torch::kCUDA, &had128);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
