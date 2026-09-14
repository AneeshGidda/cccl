//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr explicit stride_view(V base, range_difference_t<V> stride);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_convertible.h"
#include "test_macros.h"
#include "types.h"

using StrideView = cuda::std::ranges::stride_view<ContiguousCommonView>;

// [range.stride.view] does not provide a default constructor
static_assert(!cuda::std::default_initializable<StrideView>);
static_assert(cuda::std::is_constructible_v<StrideView, ContiguousCommonView, cuda::std::ptrdiff_t>);

static_assert(!test_convertible<StrideView, ContiguousCommonView, cuda::std::ptrdiff_t>(),
              "This constructor must be explicit");

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    StrideView sv(ContiguousCommonView{buffer}, 3);
    assert(sv.stride() == 3);
    assert(sv.base().begin_ == buffer);
    assert(sv.size() == 3);
  }

  {
    // a stride larger than the range keeps a single element
    StrideView sv(ContiguousCommonView{buffer}, 100);
    assert(sv.stride() == 100);
    assert(sv.size() == 1);
    assert(*sv.begin() == 0);
  }

  {
    cuda::std::ranges::stride_view<MoveOnlyView> sv(MoveOnlyView{buffer}, 2);
    assert(sv.stride() == 2);
    assert(*sv.begin() == 0);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
