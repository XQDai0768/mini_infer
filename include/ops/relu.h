#pragma once

#include "core/tensor.h"

namespace mini_infer::ops{

using tensor::Tensor;

// 普通 ReLU，创建新的输出 Tensor
Tensor relu(const Tensor& input);

// 原地 ReLU，直接修改输入数据
Tensor& relu_(Tensor& input);

}