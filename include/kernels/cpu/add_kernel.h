#pragma once

#include "core/tensor.h"

namespace mini_infer::kernels::cpu{

using tensor::Tensor;

void addKernel(const Tensor& a, const Tensor& b, Tensor& out);

}