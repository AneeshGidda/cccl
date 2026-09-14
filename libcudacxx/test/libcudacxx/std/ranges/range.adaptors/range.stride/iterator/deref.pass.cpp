//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr decltype(auto) operator*() const;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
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
    static_assert(cuda::std::same_as<decltype(*it), int&>);
    assert(&*it == buffer);
    *it = 42;
    assert(buffer[0] == 42);
    buffer[0] = 0;
  }

  {
    // dereferencing does not move the iterator
    cuda::std::ranges::stride_view<InputCommonView> sv(InputCommonView{buffer}, 3);
    auto it = sv.begin();
    assert(*it == 0);
    assert(*it == 0);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    using StrideView = cuda::std::ranges::stride_view<NonSimpleCommonView>;
    StrideView sv(NonSimpleCommonView{buffer}, 3);

    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(*it), int&>);
    *it = 42;
    assert(buffer[0] == 42);
    buffer[0] = 0;

    auto cit = cuda::std::as_const(sv).begin();
    static_assert(cuda::std::same_as<decltype(*cit), const int&>);
    assert(*cit == 0);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
