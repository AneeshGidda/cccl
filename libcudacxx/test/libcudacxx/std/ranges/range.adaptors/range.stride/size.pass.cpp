//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto size() requires sized_range<V>;
// constexpr auto size() const requires sized_range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>

#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasSize = _CCCL_REQUIRES_EXPR((T), T& t)(void(t.size()));

template <class T>
_CCCL_CONCEPT HasConstSize = _CCCL_REQUIRES_EXPR((T), const T& ct)(void(ct.size()));

static_assert(HasSize<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(HasConstSize<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(!HasSize<cuda::std::ranges::stride_view<ForwardCommonView>>);
static_assert(!HasSize<cuda::std::ranges::stride_view<InputCommonView>>);

// sized_range<V> but not sized_range<const V>, so only the non-const overload participates
static_assert(HasSize<cuda::std::ranges::stride_view<NonConstCommonView>>);
static_assert(!HasConstSize<cuda::std::ranges::stride_view<NonConstCommonView>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    // the size is rounded up
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 1).size() == 8));
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 2).size() == 4));
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 3).size() == 3));
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 5).size() == 2));
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 8).size() == 1));
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 9).size() == 1));
  }

  {
    ContiguousCommonView empty{buffer, buffer};
    assert((cuda::std::ranges::stride_view<ContiguousCommonView>(empty, 3).size() == 0));
  }

  {
    const cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    static_assert(cuda::std::unsigned_integral<decltype(sv.size())>);
    assert(sv.size() == 3);
  }

  {
    // with a `difference_type` narrower than `int`, `size()` is the matching unsigned type and
    // the division still rounds up after the operands integer-promote
    cuda::std::ranges::stride_view<NarrowDiffCommonView> sv(NarrowDiffCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.size()), unsigned short>);
    assert(sv.size() == 3);
    assert((cuda::std::ranges::stride_view<NarrowDiffCommonView>(NarrowDiffCommonView{buffer}, 1).size() == 8));
    assert((cuda::std::ranges::stride_view<NarrowDiffCommonView>(NarrowDiffCommonView{buffer}, 5).size() == 2));
    assert((cuda::std::ranges::stride_view<NarrowDiffCommonView>(NarrowDiffCommonView{buffer}, 9).size() == 1));
  }

  {
    // a non common, but sized, range
    cuda::std::ranges::stride_view<SizedRandomAccessView> sv(SizedRandomAccessView{buffer}, 3);
    assert(sv.size() == 3);
  }

  {
    // a view that is not a range when const only has the non-const size()
    cuda::std::ranges::stride_view<NonConstCommonView> sv(NonConstCommonView{buffer}, 3);
    assert(sv.size() == 3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
