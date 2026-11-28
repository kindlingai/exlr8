#pragma once

#include <optional>

#include <torch/torch.h>

// codes: uint8 [k16, c16, 32K]; k2 = 2K; codebook: 0 mcg, 1 mul1, 2 pmcgx, 3 pmul1x, +4 for the -f16 form.
void decode(torch::Tensor &out, torch::Tensor const &codes, int64_t k2, int64_t codebook);
void matvec(torch::Tensor &out, torch::Tensor const &x, torch::Tensor const &codes, int64_t k2, int64_t codebook);
void had128(torch::Tensor &out, torch::Tensor const &x, std::optional<torch::Tensor> const &pre,
            std::optional<torch::Tensor> const &post);
