#include "kernels/cpu/relu_kernel.h"
#include "core/indexing.h"
#include <cstddef>

namespace mini_infer::kernels::cpu{

void reluKernel(const Tensor& input, Tensor& out){
    const float* src = input.data<float>();
    float* dst = out.data<float>();

    const auto n = input.numel();

    if(input.isContiguous()){
        for(std::size_t i = 0; i < n; ++i){
            dst[i] = src[i];
            if(dst[i] < 0.0f) dst[i] = 0.0f;
        }
    }
    else{
        const auto& shape = input.shape();
        const auto& strides = input.strides();
        for(std::size_t i = 0; i < n; ++i){
            const std::size_t offset = tensor::computeOffset(i, shape, strides);
            dst[i] = src[offset];
            if(dst[i] < 0.0f) dst[i] = 0.0f;
        }
    }
}

void reluInplaceKernel(Tensor& input){
    float* ptr = input.data<float>();

    const auto n = input.numel();

    for(std::size_t i = 0; i < n; ++i){
        if(ptr[i] < 0.0f) ptr[i] = 0.0f;
    }
}

}
