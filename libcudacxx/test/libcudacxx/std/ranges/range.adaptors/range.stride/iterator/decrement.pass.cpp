//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr iterator& operator--() requires bidirectional_range<Base>;
// constexpr iterator operator--(int) requires bidirectional_range<Base>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasPreDecrement = _CCCL_REQUIRES_EXPR((T), T& t)(void(--t));

using ForwardIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ForwardCommonView>>;
using BidirIterator   = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<BidirectionalCommonView>>;

static_assert(!HasPreDecrement<ForwardIterator>);
static_assert(HasPreDecrement<BidirIterator>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();
    ++it;
    ++it;
    assert(*it == 6);
    assert(*--it == 3);
    assert(*--it == 0);
    assert(it == sv.begin());
  }

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it  = cuda::std::ranges::next(sv.begin());
    auto old = it--;
    static_assert(cuda::std::same_as<decltype(it--), decltype(it)>);
    assert(*old == 3);
    assert(*it == 0);
  }

  {
    // decrementing the end iterator accounts for the missing elements
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.end();
    --it;
    assert(*it == 6);
    --it;
    assert(*it == 3);
  }

  {
    // and does nothing special when nothing is missing
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 2);
    auto it = sv.end();
    --it;
    assert(*it == 6);
  }

  {
    // a bidirectional-only base, where `advance` steps one element at a time instead of jumping.
    // `end()` still carries `missing`, because the view is common and sized
    cuda::std::ranges::stride_view<SizedBidirectionalCommonView> sv(SizedBidirectionalCommonView{buffer}, 3);
    auto it = sv.end();
    --it;
    assert(*it == 6);
    --it;
    assert(*it == 3);
    auto old = it--;
    assert(*old == 3);
    assert(*it == 0);
    assert(it == sv.begin());
  }

  {
    // a bidirectional-only base that is not sized, so `end()` is `default_sentinel` and `missing`
    // can only have been recorded by walking forward off the end with `operator++`
    cuda::std::ranges::stride_view<BidirectionalCommonView> sv(BidirectionalCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    auto it = sv.begin();
    ++it;
    ++it;
    assert(*it == 6);
    ++it;
    assert(it == sv.end());
    --it;
    assert(*it == 6);
    --it;
    assert(*it == 3);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    auto it  = sv.end();
    auto old = it--;
    static_assert(cuda::std::same_as<decltype(it--), decltype(it)>);
    assert(old == sv.end());
    // decrementing the mutable end iterator still accounts for the missing elements
    assert(*it == 6);
    assert(*--it == 3);
    assert(*--it == 0);
    assert(it == sv.begin());
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
