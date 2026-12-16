#include "ops/add.h"
#include <stdexcept>
#include "kernels/cpu/add_kernel.h"

namespace mini_infer::ops{

using tensor::DeviceType;
using tensor::DataType;

Tensor add(const Tensor& a, const Tensor& b){
    if(a.shape() != b.shape()){
        throw std::invalid_argument("add: shape mismatch"); 
    }

    if(a.dtype() != b.dtype()){
        throw std::invalid_argument("add: DataType mismatch");
    }

    if(a.dtype() != DataType::FLOAT32){
        throw std::invalid_argument("add: only FLOAT32 is supported");
    }

    if(a.device() != b.device()){
        throw std::invalid_argument("add: DeviceType mismatch"); 
    }

    Tensor result = Tensor::emptyLike(a);

    switch(a.device()){
        case DeviceType::CPU :
            kernels::cpu::addKernel(a, b, result);
            break;
        case DeviceType::CUDA :
            throw std::runtime_error("add: CUDA backend not implemented");
        default:
            throw std::invalid_argument("Invalid DeviceType");
    }

    return result;
}

}