#include "core/tensor.h"
#include <utility>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "core/indexing.h"

namespace mini_infer::tensor{

Tensor::Tensor(const Shape& shape,
           DataType dtype,
           std::shared_ptr<Allocator> allocator)
        : shape_(shape),
          strides_(computeStrides(shape)),
          dtype_(dtype)
{
    storage_ = std::make_shared<Storage>(nbytes(), std::move(allocator));
}

std::size_t Tensor::numel() const {
    std::size_t ret = 1;
    for(auto item : shape_){
        if(item == 0) return 0;

        if(ret > std::numeric_limits<std::size_t>::max() / item){
            throw std::overflow_error("numel overflow");
        }
        ret *= item;
    }

    return ret;
}

std::size_t Tensor::nbytes() const{
    auto count = numel();
    auto size = elementSize(dtype_);

    //乘法溢出检查：count * size > max()  转化=> count > max() / size
    if(count > std::numeric_limits<std::size_t>::max() / size){
        throw std::overflow_error("Tensor byte size overflow");
    }

    return count * size;
}

std::size_t Tensor::ndim() const{
    return shape_.size();
}

const Shape& Tensor::shape() const{
    return shape_;
}

const Shape& Tensor::strides() const{
    return strides_;
}

Shape Tensor::computeStrides(const Shape& shape){
    Shape strides(shape.size());

    std::int64_t stride = 1;

    for(std::size_t i = shape.size(); i > 0; --i){
        auto dim = shape[i - 1];

        if(dim < 0){
            throw std::invalid_argument("Negative dimension");
        }

        strides[i - 1] = stride;

        if(dim != 0 &&
           stride > std::numeric_limits<std::int64_t>::max() / dim){
            throw std::overflow_error("Tensor shape overflow");
        }

        stride *= dim;
    }

    return strides;
}

Tensor Tensor::emptyLike(const Tensor& other){
    return emptyLike(other, other.shape_);
}

Tensor Tensor::emptyLike(const Tensor& other, const Shape& shape){
    return Tensor(shape, other.dtype_, other.storage_->allocator());
}

DataType Tensor::dtype() const{
    return dtype_;
}

DeviceType Tensor::device() const{
    return storage_->device();
}

void* Tensor::data(){
    return storage_->data();
}

const void* Tensor::data() const{
    return storage_->data();
}

//传入目标形状，进行变形
Tensor Tensor::reshape(const Shape& shape) const{
    if(!isContiguous()){
        throw std::runtime_error("reshape requires contiguous tensor");
    }

    Tensor result = *this;

    result.shape_ = shape;
    result.strides_ = computeStrides(shape);

    if(result.numel() != numel()){
        throw std::invalid_argument("reshape: element count mismatch");
    }

    return result;
}

Tensor Tensor::clone() const{
    // 1. 检查设备
    if(device() != DeviceType::CPU){
        throw std::runtime_error(
            "clone: CUDA not supported yet"
        );
    }

    // 2. 创建独立的连续 Tensor
    Tensor result = Tensor::emptyLike(*this);

    const auto n = numel();

    // 3. 处理空 Tensor
    if(n == 0) return result;

    // 4. 连续内存快速路径
    if(isContiguous()){
        std::memcpy(result.data(), data(), nbytes());
        return result;
    }

    // 5. 非连续内存通用路径
    const auto item_size = elementSize(dtype_);

    const auto* src = static_cast<const std::byte*>(data());

    auto* dst = static_cast<std::byte*>(result.data());

    for(std::size_t i = 0; i < n; ++i){
        const std::size_t offset = computeOffset(i, shape_, strides_);

        std::memcpy(dst + i * item_size, src + offset * item_size, item_size);
    }

    return result;
}

Tensor Tensor::contiguous() const{
    if(isContiguous()) return *this;

    return clone();
}

//本质computeStrides复杂度简化版
bool Tensor::isContiguous() const{
    if(numel() == 0) return true;

    std::int64_t expected_stride = 1;

    for(std::size_t i = shape_.size(); i > 0; --i){
        std::size_t dim = i - 1;

        if(shape_[dim] == 1) continue;  //维度大小为1的忽略

        if(strides_[dim] != expected_stride){
            return false;
        }

        expected_stride *= shape_[dim];
    }

    return true;
}

//交换两个维度来进行转置
Tensor Tensor::transpose(std::size_t dim0, std::size_t dim1) const{
    if(dim0 >= ndim() || dim1 >= ndim()){
        throw std::invalid_argument("transpose: invalid dim");
    }

    if(dim0 == dim1) return *this;

    Tensor result = *this;

    std::swap(result.shape_[dim0], result.shape_[dim1]);

    std::swap(result.strides_[dim0], result.strides_[dim1]);

    return result;
}

}