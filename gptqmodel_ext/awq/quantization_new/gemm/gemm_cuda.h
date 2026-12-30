#include <optional>
#include <torch/extension.h>

torch::Tensor gemm_forward_cuda_prefill(torch::Tensor _in_feats, torch::Tensor _kernel, torch::Tensor _scales, torch::Tensor _zeros, bool fp32_output, const std::optional<torch::Tensor>& _bias);
