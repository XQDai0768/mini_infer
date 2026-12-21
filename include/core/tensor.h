#pragma once

#include "types.h"
#include "storage.h"
#include <memory>
#include <cstddef>

namespace mini_infer::tensor{

class Tensor{
private:
    Shape shape_;//维度大小
    Shape strides_;//沿某个维度走一步，要在内存里跨过几个元素

    DataType dtype_;

    std::shared_ptr<Storage> storage_;

    static Shape computeStrides(const Shape& shape);
    
public:
    Tensor(const Shape& shape,
           DataType dtype,
           std::shared_ptr<Allocator> allocator);

    //~Tensor() = default;//Rule of Zero（零法则）

    std::size_t numel() const;   //返回元素个数

    std::size_t nbytes() const;  //所占字节数

    std::size_t ndim() const;    //返回维度个数

    const Shape& shape() const;

    const Shape& strides() const;

    DataType dtype() const;

    DeviceType device() const;

    void* data();

    const void* data() const;

    template<typename T>
    T* data(){
        if (dtype_ != dtype_of<T>()) {
            throw std::runtime_error("Tensor::data<T>: type mismatch");
        }
        return static_cast<T*>(storage_->data());
    }

    template<typename T>
    const T* data() const{
        if(dtype_ != dtype_of<T>()){
            throw std::runtime_error(
                "Tensor::data<T>: type mismatch"
            );
        }

        return static_cast<const T*>(storage_->data());
    }

    //改变形状
    Tensor reshape(const Shape& shape) const;

    //复制
    Tensor clone() const;

    //能否行优先连续读
    bool isContiguous() const;

    Tensor transpose(std::size_t dim0, std::size_t dim1) const;

    //创建一个形状、数据类型、分配器与输入一致，但拥有独立 Storage 的连续 Tensor
    static Tensor emptyLike(const Tensor& other);

    static Tensor emptyLike(const Tensor& other, const Shape& shape);

    Tensor contiguous() const;
};

}