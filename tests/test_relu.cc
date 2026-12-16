#include "core/cpu_allocator.h"
#include "ops/relu.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace mini_infer::tensor;
using mini_infer::ops::relu;
using mini_infer::ops::relu_;

namespace {

void checkValues(const Tensor& t, const std::vector<float>& expected){
    assert(t.numel() == expected.size());
    const auto* ptr = t.data<float>();
    for(std::size_t i = 0; i < expected.size(); ++i){
        assert(std::isnan(expected[i]) ? std::isnan(ptr[i]) : ptr[i] == expected[i]);
    }
}

void testContiguous(const Shape& shape, const std::vector<float>& values,
                    const std::vector<float>& expected){
    Tensor input(shape, DataType::FLOAT32, std::make_shared<CPUAllocator>());
    assert(input.numel() == values.size());
    auto* ptr = input.data<float>();
    if(!values.empty()) std::copy(values.begin(), values.end(), ptr);

    const auto out = relu(input);
    assert(out.shape() == shape && out.isContiguous());
    assert(out.device() == DeviceType::CPU && out.dtype() == DataType::FLOAT32);
    if(!values.empty()) assert(out.data() != ptr);
    checkValues(input, values);
    checkValues(out, expected);

    Tensor& ref = relu_(input);
    assert(&ref == &input && input.data() == ptr);
    assert(input.shape() == shape);
    checkValues(input, expected);
}

void testTransposedView(){
    Tensor base({2, 3}, DataType::FLOAT32, std::make_shared<CPUAllocator>());
    const std::vector<float> values{-1, 2, -3, 4, -5, 6};
    std::copy(values.begin(), values.end(), base.data<float>());
    auto view = base.transpose(0, 1);
    auto* original = base.data();
    assert(!view.isContiguous());

    // 普通 ReLU 的输出按转置后的逻辑顺序排列。
    auto out = relu(view);
    assert(out.shape() == Shape({3, 2}) && out.isContiguous());
    assert(out.data() != original);
    checkValues(out, {0, 4, 2, 0, 0, 6});
    out.data<float>()[0] = 99;
    checkValues(base, values);

    // 原地操作保留视图布局，原始矩阵应看到同一块内存上的修改。
    Tensor& ref = relu_(view);
    assert(&ref == &view);
    assert(view.data() == original && base.data() == original);
    assert(view.shape() == Shape({3, 2}) && view.strides() == Shape({1, 3}));
    checkValues(base, {0, 2, 0, 4, 0, 6});
    assert(out.data<float>()[0] == 99);
}

template<typename Exception>
void checkRejected(Tensor& input){
    bool rejected = false;
    try { (void)relu(input); }
    catch(const Exception&) { rejected = true; }
    assert(rejected);

    rejected = false;
    try { (void)relu_(input); }
    catch(const Exception&) { rejected = true; }
    assert(rejected);
}

// 只验证设备分发，不执行 GPU 计算。
class MockCudaAllocator : public CPUAllocator {
public:
    DeviceType device() const override { return DeviceType::CUDA; }
};

} // namespace

int main(){
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    testContiguous({2, 3}, {-2, 0, 1.5f, -inf, inf, nan}, {0, 0, 1.5f, 0, inf, nan});
    testContiguous({}, {-3}, {0});
    testContiguous({2, 0, 3}, {}, {});
    testTransposedView();

    Tensor ints({1}, DataType::INT32, std::make_shared<CPUAllocator>());
    checkRejected<std::invalid_argument>(ints);
    Tensor gpu({0}, DataType::FLOAT32, std::make_shared<MockCudaAllocator>());
    checkRejected<std::runtime_error>(gpu);
}
