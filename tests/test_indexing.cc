#include "core/indexing.h"
#include <cassert>
#include <iostream>

using namespace mini_infer::tensor;

int main(){
    assert(computeOffset(0, {}, {}) == 0);

    const Shape shape{2, 3};
    const Shape rowMajor{3, 1};
    const Shape transposed{1, 2};
    const std::size_t expected[] = {0, 2, 4, 1, 3, 5};
    for(std::size_t i = 0; i < 6; ++i){
        assert(computeOffset(i, shape, rowMajor) == i);
        assert(computeOffset(i, shape, transposed) == expected[i]);
        // 长度为 1 的维度只有坐标 0，其步长不影响结果。
        assert(computeOffset(i, {2, 1, 3}, {1, 99, 2}) == expected[i]);
    }

    // 原始 [4,3,2] 交换首尾维度，[i,j,k] 对应原始 [k,j,i]。
    std::size_t index = 0;
    for(std::size_t i = 0; i < 2; ++i){
        for(std::size_t j = 0; j < 3; ++j){
            for(std::size_t k = 0; k < 4; ++k){
                assert(computeOffset(index, {2,3,4}, {1,2,6}) == (k*3+j)*2+i);
                ++index;
            }
        }
    }
    std::cout << "All indexing tests passed!\n";
}
