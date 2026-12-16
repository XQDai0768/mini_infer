#include "core/tensor.h"
#include "core/cpu_allocator.h"

#include <iostream>
#include <cassert>
#include <cstring>
#include <vector>

using namespace mini_infer::tensor;

void testTranspose();

void testContiguous();
void testCopyBytes(DataType dtype, std::size_t width);
void testCopyEdgeCases();

int main(){
    auto allocator = std::make_shared<CPUAllocator>();

    // 1. 创建 Tensor
    Tensor a({2, 3, 4}, DataType::FLOAT32, allocator);

    assert(a.ndim() == 3);
    assert(a.numel() == 24);
    assert(a.nbytes() == 96);

    // 2. 检查 strides
    assert(a.strides() == Shape({12, 4, 1}));
    assert(a.isContiguous());

    // 3. 写入数据
    float* ptr = a.data<float>();

    for(std::size_t i = 0; i < a.numel(); ++i){
        ptr[i] = static_cast<float>(i);
    }

    // 4. 浅拷贝
    Tensor b = a;

    assert(a.data() == b.data());

    // 5. reshape
    Tensor c = a.reshape({6, 4});

    assert(c.shape() == Shape({6, 4}));
    assert(c.strides() == Shape({4, 1}));
    assert(c.data() == a.data());
    assert(c.isContiguous());

    // 验证共享内存
    c.data<float>()[0] = 100;

    assert(a.data<float>()[0] == 100);

    // 6. 深拷贝
    Tensor d = a.clone();

    assert(d.data() != a.data());
    assert(d.data<float>()[0] == 100);

    d.data<float>()[0] = 999;

    assert(a.data<float>()[0] == 100);

    // 7. 非法 reshape
    bool caught = false;

    try{
        Tensor e = a.reshape({5, 5});
    }
    catch(const std::invalid_argument&){
        caught = true;
    }

    assert(caught);

    testTranspose();
    testContiguous();
    testCopyBytes(DataType::FLOAT16, 2);
    testCopyBytes(DataType::FLOAT32, 4);
    testCopyBytes(DataType::INT32, 4);
    testCopyBytes(DataType::INT64, 8);
    testCopyEdgeCases();

    std::cout << "All Tensor tests passed!" << std::endl;

    return 0;
}

void testTranspose(){
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor a({2, 3, 4}, DataType::FLOAT32, allocator);

    Tensor b = a.transpose(1, 2);

    assert(b.shape() == Shape({2, 4, 3}));

    assert(b.strides() == Shape({12, 1, 4}));

    assert(a.data() == b.data());

    assert(!b.isContiguous());

    // 再转置一次，恢复原状
    Tensor c = b.transpose(1, 2);

    assert(c.shape() == a.shape());

    assert(c.strides() == a.strides());

    assert(c.isContiguous());
}

void testContiguous(){
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor a({2, 3}, DataType::FLOAT32, allocator);

    for(int i = 0; i < 6; ++i){
        a.data<float>()[i] = i + 1;
    }

    Tensor b = a.transpose(0, 1);

    Tensor c = b.contiguous();

    Tensor d = b.clone();

    Tensor e = a.contiguous();

    assert(!b.isContiguous());

    assert(c.isContiguous());

    assert(d.isContiguous());

    assert(e.isContiguous());

    assert(a.data() == b.data());

    assert(b.data() != c.data());

    assert(b.data() != d.data());

    assert(c.data() != d.data());

    assert(a.data() == e.data());

    assert(c.shape() == Shape({3, 2}) && c.strides() == Shape({2, 1}));
    assert(d.shape() == c.shape() && d.strides() == c.strides());
    Tensor flat = b.contiguous().reshape({6});
    float expected[] = {1, 4, 2, 5, 3, 6};

    for(int i = 0; i < 6; ++i){
        assert(c.data<float>()[i] == expected[i]);
        assert(d.data<float>()[i] == expected[i]);
        assert(flat.data<float>()[i] == expected[i]);
    }

    e.data<float>()[0] = 10;
    assert(a.data<float>()[0] == 10 && b.data<float>()[0] == 10);
    assert(c.data<float>()[0] == 1 && d.data<float>()[0] == 1);
    c.data<float>()[0] = 20;
    assert(d.data<float>()[0] == 1 && a.data<float>()[0] == 10);
}

void testCopyBytes(DataType dtype, std::size_t width){
    Tensor src({2, 3, 4}, dtype, std::make_shared<CPUAllocator>());
    // 每个字节都有独立标记，能发现只复制元素低位或把偏移写死为 4 的错误。
    std::vector<unsigned char> bytes(24 * width);
    assert(src.nbytes() == bytes.size());
    for(std::size_t i = 0; i < bytes.size(); ++i){
        bytes[i] = static_cast<unsigned char>(i + 1);
    }
    std::memcpy(src.data(), bytes.data(), bytes.size());
    const auto direct = src.clone();
    assert(direct.data() != src.data() && direct.nbytes() == bytes.size());
    assert(std::memcmp(direct.data(), bytes.data(), bytes.size()) == 0);

    const auto view = src.transpose(0, 2);
    const auto copy = view.clone();
    const auto packed = view.contiguous();
    for(const auto* out : {&copy, &packed}){
        assert(out->dtype() == dtype && out->device() == DeviceType::CPU);
        assert(out->shape() == Shape({4, 3, 2}));
        assert(out->strides() == Shape({6, 2, 1}) && out->isContiguous());
        assert(out->data() != src.data() && out->nbytes() == bytes.size());
        const auto* dst = static_cast<const unsigned char*>(out->data());
        // 从原始坐标独立推导，避免使用待验证的 computeOffset。
        for(int i = 0; i < 4; ++i){
            for(int j = 0; j < 3; ++j){
                for(int k = 0; k < 2; ++k){
                    const auto from = ((k * 3 + j) * 4 + i) * width;
                    const auto to = ((i * 3 + j) * 2 + k) * width;
                    assert(std::memcmp(dst + to, bytes.data() + from, width) == 0);
                }
            }
        }
    }
    assert(std::memcmp(src.data(), bytes.data(), bytes.size()) == 0);
}

void testCopyEdgeCases(){
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor scalar({}, DataType::INT64, allocator);
    scalar.data<std::int64_t>()[0] = -12345678901LL;
    const auto copy = scalar.clone();
    assert(copy.ndim() == 0 && copy.numel() == 1);
    assert(copy.data() != scalar.data());
    assert(copy.data<std::int64_t>()[0] == -12345678901LL);
    assert(scalar.contiguous().data() == scalar.data());

    Tensor empty({2, 0, 3}, DataType::FLOAT32, allocator);
    for(const auto& result : {empty.clone(), empty.contiguous()}){
        assert(result.shape() == empty.shape() && result.isContiguous());
        assert(result.numel() == 0 && result.nbytes() == 0);
    }

    // 交换长度为 1 的轴后步长不同，但逻辑遍历仍然连续。
    Tensor base({2, 1, 3}, DataType::INT32, allocator);
    for(int i = 0; i < 6; ++i) base.data<std::int32_t>()[i] = i;
    const auto view = base.transpose(0, 1);
    assert(view.isContiguous() && view.strides() == Shape({3, 3, 1}));
    assert(view.contiguous().data() == base.data());
    const auto packed = view.clone();
    assert(packed.shape() == view.shape() && packed.strides() == Shape({6, 3, 1}));
    assert(packed.data() != base.data());
    assert(std::memcmp(packed.data(), base.data(), base.nbytes()) == 0);
}
