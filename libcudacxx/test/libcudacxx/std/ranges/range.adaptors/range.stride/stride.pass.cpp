//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr range_difference_t<V> stride() const noexcept;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>

#include "test_macros.h"
#include "types.h"

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    const cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 4);
    assert(sv.stride() == 4);
    static_assert(
      cuda::std::same_as<decltype(sv.stride()), cuda::std::ranges::range_difference_t<ContiguousCommonView>>);
    static_assert(noexcept(sv.stride()));
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
