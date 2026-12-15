/*
    内存分配器
*/
#pragma once

#include <cstddef>
#include "types.h"

namespace mini_infer::tensor{

class Allocator{
public:
    virtual ~Allocator() = default;

    //分配
    virtual void* allocate(std::size_t bytes) = 0;

    //回收
    virtual void deallocate(void* ptr) noexcept = 0;

    //确认存储位置/设备类型
    virtual DeviceType device() const = 0;
};

}