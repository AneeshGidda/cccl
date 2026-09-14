//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr decltype(auto) operator[](difference_type n) const requires random_access_range<Base>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasSubscript = _CCCL_REQUIRES_EXPR((T), T& t)(void(t[0]));

static_assert(!HasSubscript<cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ForwardCommonView>>>);
static_assert(HasSubscript<cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ContiguousCommonView>>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();

    static_assert(cuda::std::same_as<decltype(it[0]), int&>);
    assert(it[0] == 0);
    assert(it[1] == 3);
    assert(it[2] == 6);

    ++it;
    assert(it[-1] == 0);
    assert(it[1] == 6);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    using StrideView = cuda::std::ranges::stride_view<NonSimpleCommonView>;
    StrideView sv(NonSimpleCommonView{buffer}, 3);

    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(it[0]), int&>);
    assert(it[2] == 6);
    it[1] = 42;
    assert(buffer[3] == 42);
    buffer[3] = 3;

    auto cit = cuda::std::as_const(sv).begin();
    static_assert(cuda::std::same_as<decltype(cit[0]), const int&>);
    assert(cit[1] == 3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
