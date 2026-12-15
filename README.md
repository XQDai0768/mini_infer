# MiniInfer

MiniInfer 是一个用 C++17 从零实现的推理运行时项目。**v1.0.0 实现了 CPU Tensor 和内存管理**，支持多维转置、零拷贝变形、深拷贝和连续性检查。当前可执行程序运行 Tensor 测试，尚未实现模型推理、CUDA 后端或 RPC 服务。

## 构建与测试

需要 CMake 3.16+、支持 C++17 的编译器和构建工具。无需 GPU 或第三方计算库。在项目根目录下执行以下命令（Linux 或 WSL）。

```bash
cmake -S . -B build-Debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build-Debug --parallel
(cd build-Debug && ctest --output-on-failure)
```

也可以直接运行 `./build-Debug/mini_infer`。通过时会输出 `All Tensor tests passed!`。

| CMake 目标 | 用途 |
| --- | --- |
| `mini_infer_core` | 静态库，提供 Tensor、Storage 和 CPUAllocator |
| `mini_infer` | 测试程序，默认启用，注册为 CTest 测试 `tensor` |

只需要静态库时，使用单独的构建目录。

```bash
cmake -S . -B build-core -DBUILD_TESTING=OFF
cmake --build build-core --parallel
```

## 示例：转置如何共享数据

创建一个两行三列的 Tensor，按行写入 1 到 6，再交换两个维度。

```cpp
#include "cpu_allocator.h"
#include "tensor.h"
#include <cassert>
#include <memory>

int main() {
    using namespace mini_infer::tensor;
    auto allocator = std::make_shared<CPUAllocator>();
    Tensor a({2, 3}, DataType::FLOAT32, allocator);
    for (int i = 0; i < 6; ++i) {
        a.data<float>()[i] = static_cast<float>(i + 1);
    }

    auto b = a.transpose(0, 1);
    assert(b.data() == a.data());
    assert(!b.isContiguous());
    const auto& s = b.strides();
    assert(b.data<float>()[0 * s[0] + 1 * s[1]] == 4.0f);

    auto c = a.clone();
    c.data<float>()[0] = 99.0f;
    assert(a.data<float>()[0] == 1.0f);
}
```

同一块内存中的元素始终按 `[1, 2, 3, 4, 5, 6]` 排列。下表展示各操作如何影响逻辑上的第一行。

| 表达式 | Shape | Strides | 第一行 | 与 a 共享数据 |
| --- | --- | --- | --- | --- |
| `a` | [2, 3] | [3, 1] | 1, 2, 3 | 是 |
| `a.reshape({3, 2})` | [3, 2] | [2, 1] | 1, 2 | 是 |
| `a.transpose(0, 1)` | [3, 2] | [1, 3] | 1, 4 | 是 |
| `a.clone()` | [2, 3] | [3, 1] | 1, 2, 3 | 否 |

`strides()` 以元素为单位。转置后的 `b[0, 1]` 对应偏移量 `0 × 1 + 1 × 3 = 3`，取到的值是 4。直接遍历 `data<T>()` 得到的是物理存储顺序。按逻辑顺序读取非连续 Tensor 时，需要按各维步长计算偏移。

## 内存管理

- [Tensor](include/tensor.h) 保存形状、步长和元素类型。普通拷贝、`reshape()` 和 `transpose()` 共享同一个 Storage，写入会影响所有共享该数据的视图。
- [Storage](include/storage.h) 通过 RAII 管理一块内存。最后一个持有者释放 Storage 时，Storage 调用原分配器回收内存。
- [CPUAllocator](src/cpu_allocator.cc) 使用 `malloc` 和 `free`。新分配的非空内存未经初始化，读取前需要先写入。多个 Storage 可以复用同一个分配器。

## 接口限制与测试范围

- `data<T>()` 支持 `float`、`int32_t` 和 `int64_t`。类型与 Tensor 不匹配时抛出异常。`FLOAT16` 目前仅定义了类型标识和元素字节数。
- `reshape()` 要求输入连续且元素总数不变，不支持用 `-1` 推导维度。`clone()` 目前只支持连续的 CPU Tensor。
- `transpose(i, j)` 交换任意两个有效维度，维度从 0 开始。标量形状 `{}` 有一个元素，形状 `{2, 0, 3}` 有零个元素。
- [测试](tests/test_tensor.cc) 覆盖形状与步长、浅拷贝、变形后的共享写入、深拷贝、非法变形、多维转置和二次转置恢复。测试目标在 Release 构建中也保留断言。

## 后续计划

1. 实现 CPU Add、ReLU、MatMul 和 Softmax，验证连续与非连续输入的计算结果。
2. 加载 MLP 权重，与 PyTorch 对齐推理结果。
3. 接入 CUDA 算子和自研 mini_rpc，测试动态批处理对吞吐量与尾延迟的影响。
