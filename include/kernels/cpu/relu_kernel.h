#pragma once

#include "core/tensor.h"

namespace mini_infer::kernels::cpu{

using tensor::Tensor;

void reluKernel(const Tensor& input, Tensor& out);

void reluInplaceKernel(Tensor& input);

}