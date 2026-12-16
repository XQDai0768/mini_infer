#include "core/cpu_allocator.h"
#include <cstdlib>
#include <new>
#include <stdexcept>

namespace mini_infer::tensor{

void* CPUAllocator::allocate(std::size_t bytes){
    if(bytes == 0) return nullptr;

    void* ptr = std::malloc(bytes);

    if(ptr == nullptr) throw std::bad_alloc();

    return ptr;
}

void CPUAllocator::deallocate(void* ptr) noexcept {
    std::free(ptr);
}

DeviceType CPUAllocator::device() const {
    return DeviceType::CPU;
}

}