/*
    types.h定义我们如何描述数据
*/
#pragma once

#include <vector>
#include <cstdint>//int64_t
#include <cstddef>//size_t
#include <stdexcept>

namespace mini_infer::tensor{

//存储位置
enum class DeviceType{
    CPU,
    CUDA
};

//维度内数值类型
enum class DataType{
    FLOAT32,
    FLOAT16,
    INT32,
    INT64
};

//维度大小
using Shape = std::vector<std::int64_t>;

//根据DataType查出一个元素所占字节数
inline std::size_t elementSize(DataType dtype){
    switch(dtype){
        case DataType::FLOAT16:
            return 2;
        case DataType::FLOAT32:
        case DataType::INT32:
            return 4;
        case DataType::INT64:
            return 8;
        default:
            throw std::invalid_argument("Invalid DataType");
    }
}

template<typename T>
DataType dtype_of() = delete;//加上delete: 不支持的类型会直接在编译阶段报错

template<> inline DataType dtype_of<float>()   { return DataType::FLOAT32; }
template<> inline DataType dtype_of<int32_t>() { return DataType::INT32; }
template<> inline DataType dtype_of<int64_t>() { return DataType::INT64; }

}