#include "kernels/cpu/add_kernel.h"

namespace mini_infer::kernels::cpu{

void addKernel(const Tensor& a, const Tensor& b, Tensor& out){
    if(!a.isContiguous() || !b.isContiguous()){
        throw std::invalid_argument("add: non-contiguous tensor not supported yet");
    }
    
    const float* a_ptr = a.data<float>();
    const float* b_ptr = b.data<float>();

    float* out_ptr = out.data<float>();

    const auto n = a.numel();

    for(std::size_t i = 0; i < n; ++i){
        out_ptr[i] = a_ptr[i] + b_ptr[i];
    }
}

}