#include "core/storage.h"
#include <utility>
#include <stdexcept>

namespace mini_infer::tensor{

Storage::Storage(std::size_t bytes,std::shared_ptr<Allocator> allocator)
    : data_(nullptr),
      nbytes_(bytes),
      allocator_(std::move(allocator))
{
    if(!allocator_){
        throw std::invalid_argument("Allocator is null");
    }

    data_ = allocator_->allocate(bytes);
}

Storage::~Storage(){
    if(data_ != nullptr && allocator_ != nullptr) allocator_->deallocate(data_);
}

void* Storage::data(){
    return data_;
}

const void* Storage::data() const{
    return data_;
}

std::size_t Storage::nbytes() const{
    return nbytes_;
}

DeviceType Storage::device() const{
    return allocator_->device();
}

std::shared_ptr<Allocator> Storage::allocator() const{
    return allocator_;
}

}