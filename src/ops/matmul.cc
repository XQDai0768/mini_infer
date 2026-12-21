#include "ops/matmul.h"
#include "kernels/cpu/matmul_kernel.h"
#include <stdexcept>

namespace mini_infer::ops{

using tensor::DataType;
using tensor::DeviceType;

Tensor matmul(const Tensor& a, const Tensor& b){
    if(a.ndim() != 2 || b.ndim() != 2){
        throw std::invalid_argument("Invalid dim");
    }

    if(a.shape()[1] != b.shape()[0]){
        throw std::invalid_argument("Invalid shape");
    }

    if(!a.isContiguous() || !b.isContiguous()){
        throw std::invalid_argument("Only support contiguous now");
    }

    if(a.dtype() != b.dtype()){
        throw std::invalid_argument("matmul: DataType mismatch");
    }

    if(a.dtype() != DataType::FLOAT32){
        throw std::invalid_argument("matmul: only FLOAT32 is supported");
    }

    if(a.device() != b.device()){
        throw std::invalid_argument("matmul: DeviceType mismatch");
    }

    Tensor result = Tensor::emptyLike(a, {a.shape()[0], b.shape()[1]});

    switch(a.device()){
        case DeviceType::CPU :
            kernels::cpu::matmulKernel(a, b, result);
            break;
        case DeviceType::CUDA :
            throw std::runtime_error("matmul: CUDA backend not implemented");
        default:
            throw std::invalid_argument("Invalid DeviceType");
    }

    return result;
}

}
