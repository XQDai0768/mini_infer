#include "core/tensor.h"
#include "core/cpu_allocator.h"

#include <iostream>
#include <cassert>

using namespace mini_infer::tensor;

void testTranspos();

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

    testTranspos();

    std::cout << "All Tensor tests passed!" << std::endl;

    return 0;
}

void testTranspos(){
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