#pragma once

#include "core/tensor.h"

namespace mini_infer::ops{

using tensor::Tensor;

Tensor add(const Tensor& a, const Tensor& b);

}