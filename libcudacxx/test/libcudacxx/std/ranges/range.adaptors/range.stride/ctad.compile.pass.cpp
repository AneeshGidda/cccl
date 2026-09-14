//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// template<class R>
//   stride_view(R&&, range_difference_t<R>) -> stride_view<views::all_t<R>>;

#include <cuda/std/concepts>
#include <cuda/std/ranges>

#include "test_macros.h"
#include "types.h"

TEST_FUNC void test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    ContiguousCommonView view{buffer};
    cuda::std::ranges::stride_view sv(view, 3);
    static_assert(cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<ContiguousCommonView>>);
    unused(sv);
  }

  {
    // a non-view lvalue range is wrapped in a ref_view
    cuda::std::ranges::stride_view sv(buffer, 3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::ref_view<int[8]>>>);
    unused(sv);
  }

  {
    // a non-view lvalue range of class type is wrapped in a ref_view too
    Container container{buffer};
    cuda::std::ranges::stride_view sv(container, 3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::ref_view<Container>>>);
    unused(sv);
  }

  {
    // a non-view rvalue range is wrapped in an owning_view
    cuda::std::ranges::stride_view sv(Container{buffer}, 3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::owning_view<Container>>>);
    unused(sv);
  }
}

int main(int, char**)
{
  return 0;
}
