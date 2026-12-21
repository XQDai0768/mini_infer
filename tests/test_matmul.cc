#include "core/cpu_allocator.h"
#include "ops/matmul.h"
#include <algorithm>
#include <cassert>
#include <memory>
#include <stdexcept>
#include <vector>

using mini_infer::ops::matmul;
using namespace mini_infer::tensor;

namespace {
Tensor matrix(const Shape& shape, const std::vector<float>& values){
    Tensor t(shape, DataType::FLOAT32, std::make_shared<CPUAllocator>());
    assert(t.numel() == values.size());
    if(!values.empty()) std::copy(values.begin(), values.end(), t.data<float>());
    return t;
}

void checkProduct(const Tensor& a, const Tensor& b, const std::vector<float>& expected){
    const auto out = matmul(a, b);
    assert(out.shape() == Shape({a.shape()[0], b.shape()[1]}));
    assert(out.isContiguous() && out.dtype() == DataType::FLOAT32);
    assert(out.device() == DeviceType::CPU && out.numel() == expected.size());
    if(!expected.empty()){
        assert(out.data() != a.data() && out.data() != b.data());
        assert(std::equal(expected.begin(), expected.end(), out.data<float>()));
    }
}

void expectInvalid(const Tensor& a, const Tensor& b){
    try{
        (void)matmul(a, b);
    }catch(const std::invalid_argument&){
        return;
    }
    throw std::runtime_error("matmul accepted invalid inputs");
}
}

int main(){
    const auto a = matrix({2,3}, {1,2,3,4,5,6});
    const auto b = matrix({3,2}, {7,8,9,10,11,12});
    checkProduct(a, b, {58,64,139,154});
    // M、K、N 各不相同，避免方阵掩盖行跨度错误。
    checkProduct(a, matrix({3,4}, {1,0,0,1, 0,1,0,-1, 0,0,1,2}),
                 {1,2,3,5, 4,5,6,11});
    checkProduct(a, matrix({3,3}, {1,0,0, 0,1,0, 0,0,1}), {1,2,3,4,5,6});
    checkProduct(matrix({1,3}, {-1,2,3}), matrix({3,1}, {1,2,-3}), {-6});
    checkProduct(matrix({1,1}, {-0.5f}), matrix({1,1}, {3}), {-1.5f});

    // K 为零仍有 M*N 个输出元素，M 或 N 为零时输出为空。
    checkProduct(matrix({2,0}, {}), matrix({0,3}, {}), {0,0,0,0,0,0});
    checkProduct(matrix({0,3}, {}), b, {});
    checkProduct(a, matrix({3,0}, {}), {});

    expectInvalid(a, a);
    expectInvalid(matrix({3}, {1,2,3}), b);
    expectInvalid(a, b.reshape({3,1,2}));
    Tensor ints({2,2}, DataType::INT32, std::make_shared<CPUAllocator>());
    expectInvalid(ints, ints);
    expectInvalid(ints, a);

    // K > N：错误地读取 B[k,k] 会在最后一次迭代越界。
    checkProduct(b.transpose(0,1), b, {251,278,278,308});
    checkProduct(a, a.transpose(0,1), {14,32,32,77});

    // 同一组逻辑矩阵，用不同物理布局表示。M=2, K=3, N=4。
    const auto left = matrix({3,2}, {1,4, 2,5, 3,6}).transpose(0,1);
    const auto right = matrix({4,3}, {1,0,0, 0,1,0, 0,0,1, 1,-1,2}).transpose(0,1);
    assert(!left.isContiguous() && !right.isContiguous());
    const std::vector<float> expected{1,2,3,5, 4,5,6,11};
    checkProduct(left, matrix({3,4}, {1,0,0,1, 0,1,0,-1, 0,0,1,2}), expected);
    checkProduct(a, right, expected);
    checkProduct(left, right, expected);
    checkProduct(left, matrix({3,0}, {}), {});
    checkProduct(matrix({0,3}, {}), right, {});
    expectInvalid(left, a);
}
