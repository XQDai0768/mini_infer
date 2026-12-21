#include "kernels/cpu/matmul_kernel.h"

namespace mini_infer::kernels::cpu {

namespace {

void matmulNaive(const Tensor& a, const Tensor& b, Tensor& out){

    const float* A = a.data<float>();
    const float* B = b.data<float>();
    float* C = out.data<float>();

    const std::size_t M = a.shape()[0];
    const std::size_t K = a.shape()[1];
    const std::size_t N = b.shape()[1];

    for(std::size_t i = 0; i < M; ++i){
        for(std::size_t j = 0; j < N; ++j){

            float sum = 0.0f;

            for(std::size_t k = 0; k < K; ++k){
                sum += A[i * K + k] * B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
}

void matmulStrided(const Tensor& a, const Tensor& b, Tensor& out){

    const float* A = a.data<float>();
    const float* B = b.data<float>();
    float* C = out.data<float>();

    const std::size_t M = a.shape()[0];
    const std::size_t K = a.shape()[1];
    const std::size_t N = b.shape()[1];

    const auto& strides_a = a.strides();
    const auto& strides_b = b.strides();

    const std::size_t sa0 = strides_a[0];
    const std::size_t sa1 = strides_a[1];

    const std::size_t sb0 = strides_b[0];
    const std::size_t sb1 = strides_b[1];

    for(std::size_t i = 0; i < M; ++i){
        for(std::size_t j = 0; j < N; ++j){

            float sum = 0.0f;

            for(std::size_t k = 0; k < K; ++k){

                const std::size_t offset_a = i * sa0 + k * sa1;
                const std::size_t offset_b = k * sb0 + j * sb1;

                sum += A[offset_a] * B[offset_b];
            }

            C[i * N + j] = sum;
        }
    }
}

}

void matmulKernel(const Tensor& a, const Tensor& b, Tensor& out){
    if(a.isContiguous() && b.isContiguous()) matmulNaive(a, b, out);
    else matmulStrided(a, b, out);
}

}
