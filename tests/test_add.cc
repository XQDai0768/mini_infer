#include "ops/add.h"
#include "core/cpu_allocator.h"
#include <cassert>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace mini_infer::ops;
using namespace mini_infer::tensor;

namespace {

void testElementwise(const Shape& shape, std::size_t count){
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor a(shape, DataType::FLOAT32, allocator);
    Tensor b(shape, DataType::FLOAT32, allocator);
    assert(a.numel() == count && b.numel() == count);

    // 使用能精确表示的二进制小数，覆盖正数、负数和零。
    for(std::size_t i = 0; i < count; ++i){
        a.data<float>()[i] = static_cast<float>(i) - 2.0f;
        b.data<float>()[i] = 1.0f - 0.5f * static_cast<float>(i);
    }

    Tensor out = add(a, b);
    assert(out.shape() == shape);
    assert(out.numel() == count);
    assert(out.dtype() == DataType::FLOAT32);
    assert(out.device() == DeviceType::CPU);
    assert(out.isContiguous());
    if(count == 0){
        assert(out.nbytes() == 0);
        return;
    }

    assert(out.data() != a.data() && out.data() != b.data());
    for(std::size_t i = 0; i < count; ++i){
        const float x = static_cast<float>(i);
        assert(out.data<float>()[i] == 0.5f * x - 1.0f);
        assert(a.data<float>()[i] == x - 2.0f);
        assert(b.data<float>()[i] == 1.0f - 0.5f * x);
    }
    out.data<float>()[0] = 99.0f;
    assert(a.data<float>()[0] == -2.0f && b.data<float>()[0] == 1.0f);
}

template<typename Exception>
void expectAddError(const Tensor& a, const Tensor& b, const char* scenario){
    try{
        (void)add(a, b);
    }catch(const Exception&){
        return;
    }
    throw std::runtime_error(scenario);
}

void testInvalidInputs(){
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor a({2, 3}, DataType::FLOAT32, allocator);
    Tensor b({3, 2}, DataType::FLOAT32, allocator);
    Tensor ints({2, 3}, DataType::INT32, allocator);
    expectAddError<std::invalid_argument>(a, b, "accepted mismatched shapes");
    expectAddError<std::invalid_argument>(a, ints, "accepted mixed dtypes");
    expectAddError<std::invalid_argument>(ints, ints, "accepted INT32");

}

// 按物理顺序填充，方便从原始坐标独立计算期望值。
Tensor sequence(const Shape& shape, float scale){
    Tensor t(shape, DataType::FLOAT32, std::make_shared<CPUAllocator>());
    for(std::size_t i = 0; i < t.numel(); ++i){
        t.data<float>()[i] = scale * static_cast<float>(i + 1);
    }
    return t;
}

void testMixedLayouts(){
    auto a = sequence({2, 3}, 10);
    auto b = sequence({3, 2}, 1).transpose(0, 1);
    assert(!b.isContiguous());
    auto lhs = add(b, a);
    auto rhs = add(a, b);
    const float expected[] = {11, 23, 35, 42, 54, 66};
    for(const auto* out : {&lhs, &rhs}){
        assert(out->shape() == a.shape() && out->isContiguous());
        assert(out->data() != a.data() && out->data() != b.data());
        for(std::size_t i = 0; i < 6; ++i){
            assert(out->data<float>()[i] == expected[i]);
        }
    }
    lhs.data<float>()[0] = -1;
    assert(a.data<float>()[0] == 10 && b.data<float>()[0] == 1);
}

void testDifferentStrides(){
    auto a = sequence({4, 3, 2}, 100).transpose(0, 2);
    auto b = sequence({2, 4, 3}, 1).transpose(1, 2);
    assert(!a.isContiguous() && !b.isContiguous());
    assert(a.strides() != b.strides());
    auto out = add(a, b);
    assert(out.shape() == Shape({2, 3, 4}) && out.isContiguous());
    int n = 0;
    for(int i = 0; i < 2; ++i){
        for(int j = 0; j < 3; ++j){
            for(int k = 0; k < 4; ++k){
                // 原始坐标分别为 [k,j,i] 和 [i,k,j]。
                const int left = (k*3+j)*2+i;
                const int right = (i*4+k)*3+j;
                assert(out.data<float>()[n] == 100*(left+1) + right+1);
                ++n;
            }
        }
    }
}

void testFourDimensionalView(){
    auto view = sequence({2, 4, 3, 5}, 1).transpose(1, 2);
    auto out = add(view, view);
    assert(out.shape() == Shape({2, 3, 4, 5}) && out.isContiguous());
    int n = 0;
    for(int batch = 0; batch < 2; ++batch){
        for(int head = 0; head < 3; ++head){
            for(int token = 0; token < 4; ++token){
                for(int d = 0; d < 5; ++d){
                    const int src = ((batch*4+token)*3+head)*5+d;
                    assert(out.data<float>()[n] == 2*(src+1));
                    ++n;
                }
            }
        }
    }
}

// 仅模拟设备标识，用空 Tensor 测试分发，不需要 GPU 或显存。
class MockCudaAllocator : public CPUAllocator {
public:
    DeviceType device() const override { return DeviceType::CUDA; }
};

void testDeviceDispatch(){
    Tensor cpu({0}, DataType::FLOAT32, std::make_shared<CPUAllocator>());
    Tensor gpu({0}, DataType::FLOAT32, std::make_shared<MockCudaAllocator>());
    expectAddError<std::invalid_argument>(cpu, gpu, "accepted mixed devices");
    expectAddError<std::runtime_error>(gpu, gpu, "accepted unsupported CUDA");
}

} // namespace

int main(){
    testElementwise({}, 1);
    testElementwise({5}, 5);
    testElementwise({2, 3}, 6);
    testElementwise({2, 3, 4}, 24);
    testElementwise({2, 0, 3}, 0);
    testMixedLayouts();
    testDifferentStrides();
    testFourDimensionalView();
    testInvalidInputs();
    testDeviceDispatch();
    std::cout << "All Add tests passed!\n";
}
