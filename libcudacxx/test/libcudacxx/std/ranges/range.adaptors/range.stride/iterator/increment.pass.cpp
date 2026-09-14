//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr iterator& operator++();
// constexpr void operator++(int);
// constexpr iterator operator++(int) requires forward_range<Base>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();
    assert(*it == 0);
    assert(*++it == 3);
    assert(*++it == 6);
    ++it;
    assert(it == sv.end());
  }

  {
    // the forward_range overload
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it  = sv.begin();
    auto old = it++;
    static_assert(cuda::std::same_as<decltype(it++), decltype(it)>);
    assert(*old == 0);
    assert(*it == 3);
  }

  {
    // the non-forward_range overload
    cuda::std::ranges::stride_view<InputCommonView> sv(InputCommonView{buffer}, 3);
    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(it++), void>);
    it++;
    assert(*it == 3);
  }

  {
    // incrementing past the end clamps to the end and records the missing elements
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 5);
    auto it = sv.begin();
    ++it;
    assert(*it == 5);
    ++it;
    assert(it == sv.end());
    // 8 elements with a stride of 5 leaves two elements missing, so stepping back lands on 5
    --it;
    assert(*it == 5);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    auto it  = sv.begin();
    auto old = it++;
    static_assert(cuda::std::same_as<decltype(it++), decltype(it)>);
    assert(*old == 0);
    assert(*it == 3);
    assert(*++it == 6);
    ++it;
    assert(it == sv.end());
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
