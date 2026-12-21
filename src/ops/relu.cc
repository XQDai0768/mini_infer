#include "ops/relu.h"
#include "kernels/cpu/relu_kernel.h"
#include <stdexcept>

namespace mini_infer::ops{

using tensor::DataType;
using tensor::DeviceType;

Tensor relu(const Tensor& input){
    if(input.dtype() != DataType::FLOAT32){
        throw std::invalid_argument("relu: only FLOAT32 is supported");
    }

    Tensor result = Tensor::emptyLike(input);

    switch(input.device()){
        case DeviceType::CPU :
            kernels::cpu::reluKernel(input, result);
            break;
        case DeviceType::CUDA :
            throw std::runtime_error("relu: CUDA backend not implemented");
        default:
            throw std::invalid_argument("Invalid DeviceType");
    }

    return result;
}

Tensor& relu_(Tensor& input){

    if(input.dtype() != DataType::FLOAT32){
        throw std::invalid_argument("relu_: only FLOAT32 is supported");
    }

    switch(input.device()){
        case DeviceType::CPU :
            kernels::cpu::reluInplaceKernel(input);
            break;
        case DeviceType::CUDA :
            throw std::runtime_error("relu_: CUDA backend not implemented");
        default:
            throw std::invalid_argument("Invalid DeviceType");
    }

    return input;
}

}