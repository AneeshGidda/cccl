//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto end() requires (!simple-view<V>);
// constexpr auto end() const requires range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasEnd = _CCCL_REQUIRES_EXPR((T), T& t)(void(t.end()));

template <class T>
_CCCL_CONCEPT HasConstEnd = _CCCL_REQUIRES_EXPR((T), const T& ct)(void(ct.end()));

template <class T>
using EndType = decltype(cuda::std::declval<T&>().end());

template <class T>
using ConstEndType = decltype(cuda::std::declval<const T&>().end());

static_assert(HasEnd<cuda::std::ranges::stride_view<NonConstCommonView>>);
static_assert(!HasConstEnd<cuda::std::ranges::stride_view<NonConstCommonView>>);

// simple-view<V>, so only the const overload participates and both spellings select it
static_assert(cuda::std::same_as<EndType<cuda::std::ranges::stride_view<ContiguousCommonView>>,
                                 ConstEndType<cuda::std::ranges::stride_view<ContiguousCommonView>>>);
// !simple-view<V>, so the non-const overload is a distinct type
static_assert(!cuda::std::same_as<EndType<cuda::std::ranges::stride_view<NonSimpleCommonView>>,
                                  ConstEndType<cuda::std::ranges::stride_view<NonSimpleCommonView>>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    // common_range && sized_range && forward_range: end() is an iterator carrying "missing"
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(sv.end() == cuda::std::ranges::next(sv.begin(), 3));
    // 8 elements with a stride of 3 leaves one element missing past the end
    auto it = sv.end();
    --it;
    assert(*it == 6);
  }

  {
    // the same, without any missing elements
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 4);
    auto it = sv.end();
    --it;
    assert(*it == 4);
    --it;
    assert(*it == 0);
    assert(it == sv.begin());
  }

  {
    // a bidirectional common sized range takes the same branch
    cuda::std::ranges::stride_view<SizedBidirectionalCommonView> sv(SizedBidirectionalCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    auto it = sv.end();
    --it;
    assert(*it == 6);
  }

  {
    // the same branch again, but with a `difference_type` narrower than `int`, where the
    // subexpressions of `missing` integer-promote and only land back in range once converted back
    cuda::std::ranges::stride_view<NarrowDiffCommonView> sv(NarrowDiffCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<cuda::std::ranges::range_difference_t<decltype(sv)>, short>);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    auto it = sv.end();
    --it;
    assert(*it == 6);
    --it;
    assert(*it == 3);
    --it;
    assert(*it == 0);
    assert(it == sv.begin());
  }

  {
    // common_range && !bidirectional_range: end() is an iterator with no missing elements
    cuda::std::ranges::stride_view<ForwardCommonView> sv(ForwardCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(cuda::std::ranges::next(sv.begin(), 3) == sv.end());
  }

  {
    // input ranges are not bidirectional either
    cuda::std::ranges::stride_view<InputCommonView> sv(InputCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
  }

  {
    // otherwise: end() is default_sentinel
    cuda::std::ranges::stride_view<SizedRandomAccessView> sv(SizedRandomAccessView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(sv.end() - sv.begin() == 3);
  }

  {
    // bidirectional but neither common nor sized
    cuda::std::ranges::stride_view<BidirectionalCommonView> sv(BidirectionalCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
  }

  {
    // forward, but not a common_range
    cuda::std::ranges::stride_view<ForwardNonCommonView> sv(ForwardNonCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
  }

  {
    // the const overload mirrors the non-const one
    const cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    assert(sv.end() == cuda::std::ranges::next(sv.begin(), 3));
    // `operator==` only looks at the underlying iterator, so step back to observe that the const
    // body computed `missing` as well
    auto it = sv.end();
    --it;
    assert(*it == 6);
  }

  {
    // the non-const body takes the first branch on its own, without borrowing `const V`
    cuda::std::ranges::stride_view<NonConstCommonView> sv(NonConstCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    auto it = sv.end();
    --it;
    assert(*it == 6);
  }

  {
    // the same, with a stride that divides evenly, so "missing" must collapse to zero
    cuda::std::ranges::stride_view<NonConstCommonView> sv(NonConstCommonView{buffer}, 4);
    auto it = sv.end();
    assert(it - sv.begin() == 2);
    --it;
    assert(*it == 4);
    --it;
    assert(*it == 0);
    assert(it == sv.begin());
  }

  {
    // the non-const body takes the second branch: common_range && !bidirectional_range
    cuda::std::ranges::stride_view<NonConstForwardCommonView> sv(NonConstForwardCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(cuda::std::ranges::next(sv.begin(), 3) == sv.end());
  }

  {
    // the non-const body falls through to default_sentinel: common and bidirectional, but not sized
    cuda::std::ranges::stride_view<NonConstBidirectionalCommonView> sv(NonConstBidirectionalCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(cuda::std::ranges::next(sv.begin(), 3) == sv.end());
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
