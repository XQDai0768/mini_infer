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

}

void matmulKernel(const Tensor& a, const Tensor& b, Tensor& out){
    matmulNaive(a, b, out);
}

}