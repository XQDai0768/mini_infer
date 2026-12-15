#pragma once

#include "allocator.h"

namespace mini_infer::tensor{

class CPUAllocator : public Allocator{
public:
    void* allocate(std::size_t bytes) override;
    void deallocate(void* ptr) noexcept override;
    DeviceType device() const override;
};

}