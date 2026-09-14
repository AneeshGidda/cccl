//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr iterator(iterator<!Const> other)
//   requires Const && convertible_to<iterator_t<V>, iterator_t<Base>>
//            && convertible_to<sentinel_t<V>, sentinel_t<Base>>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_macros.h"

using StrideView          = cuda::std::ranges::stride_view<NonSimpleCommonView>;
using StrideIterator      = cuda::std::ranges::iterator_t<StrideView>;
using ConstStrideIterator = cuda::std::ranges::iterator_t<const StrideView>;

static_assert(!cuda::std::same_as<StrideIterator, ConstStrideIterator>);
// the conversion only goes from non-const to const
static_assert(cuda::std::convertible_to<StrideIterator, ConstStrideIterator>);
static_assert(!cuda::std::convertible_to<ConstStrideIterator, StrideIterator>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    StrideView sv(NonSimpleCommonView{buffer}, 3);
    StrideIterator it       = sv.begin();
    ConstStrideIterator cit = it;
    assert(*cit == 0);
    assert(cit == cuda::std::as_const(sv).begin());
  }

  {
    // the "missing" count is carried across the conversion
    StrideView sv(NonSimpleCommonView{buffer}, 3);
    StrideIterator it       = sv.end();
    ConstStrideIterator cit = it;
    --cit;
    assert(*cit == 6);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
