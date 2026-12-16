#pragma once

#include "core/types.h"
#include <cstddef>

namespace mini_infer::tensor {

/*
将行优先逻辑索引映射为物理元素偏移。
调用前保证：
1. shape.size() == strides.size()
2. index < numel()
3. shape 和 strides 来自合法 Tensor
4. 当前仅支持非负 stride
*/
inline std::size_t computeOffset(std::size_t index, const Shape& shape, const Shape& strides)
{
    std::size_t offset = 0;
    std::size_t remaining = index;

    for(std::size_t i = shape.size(); i > 0; --i){
        const auto dim = i - 1;

        const auto coord = remaining % shape[dim];

        remaining /= shape[dim];

        offset += coord * strides[dim];
    }

    return offset;
}

}