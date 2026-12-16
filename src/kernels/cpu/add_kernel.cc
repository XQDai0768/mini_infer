#include "kernels/cpu/add_kernel.h"
#include "core/indexing.h"

namespace mini_infer::kernels::cpu{

namespace{

using tensor::computeOffset;

void addContiguous(const Tensor& a, const Tensor& b, Tensor& out){

    const float* a_ptr = a.data<float>();
    const float* b_ptr = b.data<float>();

    float* out_ptr = out.data<float>();

    const auto n = a.numel();

    for(std::size_t i = 0; i < n; ++i){
        out_ptr[i] = a_ptr[i] + b_ptr[i];
    }
}

void addStrided(const Tensor& a, const Tensor& b, Tensor& out){
    const float* a_ptr = a.data<float>();
    const float* b_ptr = b.data<float>();

    float* out_ptr = out.data<float>();

    const auto n = a.numel();
    const auto& shape = a.shape();
    const auto& strides_a = a.strides();
    const auto& strides_b = b.strides();

    for(std::size_t i = 0; i < n; ++i){
        const std::size_t offset_a = computeOffset(i, shape, strides_a);
        const std::size_t offset_b = computeOffset(i, shape, strides_b);
        out_ptr[i] = a_ptr[offset_a] + b_ptr[offset_b];
    }
}

}

void addKernel(const Tensor& a, const Tensor& b, Tensor& out){
    if(a.isContiguous() && b.isContiguous()) addContiguous(a, b, out);
    else addStrided(a, b, out);
}

}