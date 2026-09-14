//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// friend constexpr range_rvalue_reference_t<Base> iter_move(const iterator& i);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();

    static_assert(cuda::std::same_as<decltype(cuda::std::ranges::iter_move(it)), int&&>);
    static_assert(noexcept(cuda::std::ranges::iter_move(it)));
    assert(cuda::std::ranges::iter_move(it) == 0);

    ++it;
    assert(cuda::std::ranges::iter_move(it) == 3);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    using StrideView = cuda::std::ranges::stride_view<NonSimpleCommonView>;
    StrideView sv(NonSimpleCommonView{buffer}, 3);

    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(cuda::std::ranges::iter_move(it)), int&&>);
    static_assert(noexcept(cuda::std::ranges::iter_move(it)));
    assert(cuda::std::ranges::iter_move(it) == 0);

    auto cit = cuda::std::as_const(sv).begin();
    static_assert(cuda::std::same_as<decltype(cuda::std::ranges::iter_move(cit)), const int&&>);
    assert(cuda::std::ranges::iter_move(cit) == 0);
  }

  {
    // the underlying iterator customizes `iter_move`, so `stride_view` has to forward to it
    cuda::std::ranges::stride_view<CustomizedCommonView> sv(CustomizedCommonView{buffer}, 3);
    auto it = sv.begin();

    static_assert(cuda::std::same_as<decltype(cuda::std::ranges::iter_move(it)), int>);
    static_assert(!noexcept(cuda::std::ranges::iter_move(it)));
    assert(*it == 0);
    assert(cuda::std::ranges::iter_move(it) == 100);

    ++it;
    assert(*it == 3);
    assert(cuda::std::ranges::iter_move(it) == 103);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
