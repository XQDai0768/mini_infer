/*
    管理内存的生命周期
*/
#pragma once

#include "allocator.h"
#include <memory>

namespace mini_infer::tensor{

class Storage{
private:
    void* data_;
    std::size_t nbytes_;
    std::shared_ptr<Allocator> allocator_;
public:
    Storage(std::size_t bytes,
                std::shared_ptr<Allocator> allocator);

    ~Storage();

    Storage(const Storage&) = delete;

    Storage& operator=(const Storage&) = delete;

    void* data();

    const void* data() const;

    std::size_t nbytes() const;

    DeviceType device() const;

    std::shared_ptr<Allocator> allocator() const;
};

}