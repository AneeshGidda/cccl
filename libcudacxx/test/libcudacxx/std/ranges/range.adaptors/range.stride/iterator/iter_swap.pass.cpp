//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// friend constexpr void iter_swap(const iterator& x, const iterator& y)
//   requires indirectly_swappable<iterator_t<Base>>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasIterSwap = _CCCL_REQUIRES_EXPR((T), T& t)(cuda::std::ranges::iter_swap(t, t));

using NonSimpleStrideView = cuda::std::ranges::stride_view<NonSimpleCommonView>;

// swapping writes through the iterator, so it is gone once the underlying iterator is `const int*`
static_assert(HasIterSwap<cuda::std::ranges::iterator_t<NonSimpleStrideView>>);
static_assert(!HasIterSwap<cuda::std::ranges::iterator_t<const NonSimpleStrideView>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = cuda::std::ranges::next(sv.begin());

    static_assert(cuda::std::same_as<decltype(cuda::std::ranges::iter_swap(it1, it2)), void>);
    static_assert(noexcept(cuda::std::ranges::iter_swap(it1, it2)));

    cuda::std::ranges::iter_swap(it1, it2);
    assert(buffer[0] == 3);
    assert(buffer[3] == 0);
    assert(*it1 == 3);
    assert(*it2 == 0);

    // restore the shared buffer for the next block
    cuda::std::ranges::iter_swap(it1, it2);
  }

  {
    // the same through the mutable `iterator<false>` of a non-`simple-view`
    NonSimpleStrideView sv(NonSimpleCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = cuda::std::ranges::next(sv.begin());

    cuda::std::ranges::iter_swap(it1, it2);
    assert(buffer[0] == 3);
    assert(buffer[3] == 0);
    assert(*it1 == 3);
    assert(*it2 == 0);

    // restore the shared buffer for the next block
    cuda::std::ranges::iter_swap(it1, it2);
  }

  {
    // the underlying iterator customizes `iter_swap`, so `stride_view` has to forward to it
    cuda::std::ranges::stride_view<CustomizedCommonView> sv(CustomizedCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = cuda::std::ranges::next(sv.begin());

    static_assert(!noexcept(cuda::std::ranges::iter_swap(it1, it2)));
    assert(*it1 == 0);
    assert(*it2 == 3);

    cuda::std::ranges::iter_swap(it1, it2);
    assert(buffer[0] == 13);
    assert(buffer[3] == 10);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
