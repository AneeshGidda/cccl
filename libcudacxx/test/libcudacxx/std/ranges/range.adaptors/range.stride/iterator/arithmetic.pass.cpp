//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr iterator& operator+=(difference_type n) requires random_access_range<Base>;
// constexpr iterator& operator-=(difference_type n) requires random_access_range<Base>;
// friend constexpr iterator operator+(const iterator& i, difference_type n);
// friend constexpr iterator operator+(difference_type n, const iterator& i);
// friend constexpr iterator operator-(const iterator& i, difference_type n);
// friend constexpr difference_type operator-(const iterator& x, const iterator& y);
// friend constexpr difference_type operator-(default_sentinel_t y, const iterator& x);
// friend constexpr difference_type operator-(const iterator& x, default_sentinel_t y);

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_macros.h"

// A sentinel that counts how many times it is compared against an iterator. Walking a range to
// find its end costs one comparison per element, computing the distance in constant time does not.
struct CountingSentinel
{
  int* end_         = nullptr;
  int* comparisons_ = nullptr;

  TEST_FUNC constexpr bool equals(const RandomAccessIter& i) const
  {
    if (comparisons_ != nullptr)
    {
      ++*comparisons_;
    }
    return base(i) == end_;
  }

  TEST_FUNC friend constexpr bool operator==(const RandomAccessIter& i, const CountingSentinel& s)
  {
    return s.equals(i);
  }
  TEST_FUNC friend constexpr bool operator==(const CountingSentinel& s, const RandomAccessIter& i)
  {
    return s.equals(i);
  }
  TEST_FUNC friend constexpr bool operator!=(const RandomAccessIter& i, const CountingSentinel& s)
  {
    return !s.equals(i);
  }
  TEST_FUNC friend constexpr bool operator!=(const CountingSentinel& s, const RandomAccessIter& i)
  {
    return !s.equals(i);
  }
};

// `random_access_range`, but the sentinel is not a `sized_sentinel_for` the iterator
struct CountingSentinelView : cuda::std::ranges::view_base
{
  int* begin_       = nullptr;
  int* end_         = nullptr;
  int* comparisons_ = nullptr;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr CountingSentinelView(int (&buffer)[N], int& comparisons)
      : begin_(buffer)
      , end_(buffer + N)
      , comparisons_(&comparisons)
  {}

  TEST_FUNC constexpr RandomAccessIter begin() const
  {
    return RandomAccessIter(begin_);
  }

  TEST_FUNC constexpr CountingSentinel end() const
  {
    return CountingSentinel{end_, comparisons_};
  }
};
static_assert(cuda::std::ranges::random_access_range<CountingSentinelView>);
static_assert(!cuda::std::sized_sentinel_for<cuda::std::ranges::sentinel_t<CountingSentinelView>,
                                             cuda::std::ranges::iterator_t<CountingSentinelView>>);

template <class T>
_CCCL_CONCEPT HasPlusEqual = _CCCL_REQUIRES_EXPR((T), T& t)(void(t += 1));

template <class T>
_CCCL_CONCEPT HasMinus = _CCCL_REQUIRES_EXPR((T), T& t)(void(t - t));

using ForwardIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ForwardCommonView>>;
using RandomIterator  = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ContiguousCommonView>>;

static_assert(!HasPlusEqual<ForwardIterator>);
static_assert(HasPlusEqual<RandomIterator>);

// operator- between iterators only needs a sized sentinel, not random access
static_assert(!HasMinus<ForwardIterator>);
static_assert(HasMinus<RandomIterator>);
static_assert(HasMinus<cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<SizedInputCommonView>>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();

    it += 2;
    assert(*it == 6);
    it -= 1;
    assert(*it == 3);

    assert(*(it + 1) == 6);
    assert(*(1 + it) == 6);
    assert(*(it - 1) == 0);
    assert(*it == 3);
  }

  {
    // stepping past the end and back again
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();
    it += 3;
    assert(it == sv.end());
    it -= 1;
    assert(*it == 6);
  }

  {
    // stepping back more than one stride at a time must carry the "missing" count correctly
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.end();
    it -= 2;
    assert(*it == 3);
    it = sv.end();
    it -= 3;
    assert(*it == 0);
    assert(it == sv.begin());
  }

  {
    // adding zero is a no-op, and in particular must not discard "missing"
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it = sv.begin();
    it += 0;
    assert(it == sv.begin());

    // 8 elements over a stride of 3 leaves end() with a non-zero "missing", and clearing it here
    // would make the distance below read 2 instead of 3
    auto end_it = sv.end();
    end_it += 0;
    assert(end_it == sv.end());
    assert(end_it - sv.begin() == 3);
    --end_it;
    assert(*end_it == 6);
  }

  {
    // the distance between two iterators is measured in strides
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    assert(sv.end() - sv.begin() == 3);
    assert(sv.begin() - sv.end() == -3);
    assert(cuda::std::ranges::next(sv.begin()) - sv.begin() == 1);
  }

  {
    // the same, for a range that does not divide evenly
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 5);
    assert(sv.end() - sv.begin() == 2);
  }

  {
    // input ranges round the difference up instead of correcting with "missing"
    cuda::std::ranges::stride_view<SizedInputCommonView> sv(SizedInputCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = sv.begin();
    ++it2;
    assert(it2 - it1 == 1);
    assert(it1 - it2 == -1);

    // walk to the end so the underlying distance is not a multiple of the stride, where 8
    // elements over a stride of 3 must round up to 3 and truncating division would give 2
    ++it2;
    ++it2;
    assert(it2 == sv.end());
    assert(it2 - it1 == 3);
    assert(it1 - it2 == -3);
  }

  {
    // random_access_range does not imply a sized sentinel, so the bounds check in operator+= has
    // to stay in constant time, because computing the distance to the end would walk the range
    int large[64] = {};
    for (int i = 0; i < 64; ++i)
    {
      large[i] = i;
    }

    int comparisons = 0;
    cuda::std::ranges::stride_view<CountingSentinelView> sv(CountingSentinelView{large, comparisons}, 3);
    auto it = sv.begin();

    comparisons = 0;
    it += 2;
    // advancing compares against the end once per element of the last stride, never once per
    // element of the range, so one stride of 3 is jumped over unchecked and only the last is walked
    assert(comparisons <= 4);
    assert(*it == 6);

    it -= 1;
    assert(*it == 3);
    assert(*(it + 1) == 6);
    assert(*(it - 1) == 0);
  }

  {
    // differences against default_sentinel
    cuda::std::ranges::stride_view<SizedRandomAccessView> sv(SizedRandomAccessView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv.end()), cuda::std::default_sentinel_t>);
    assert(sv.end() - sv.begin() == 3);
    assert(sv.begin() - sv.end() == -3);
    assert(sv.end() - cuda::std::ranges::next(sv.begin()) == 2);
  }

  {
    // the arithmetic operators on the mutable `iterator<false>` of a non-`simple-view`
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    auto it = sv.begin();

    it += 2;
    assert(*it == 6);
    it -= 1;
    assert(*it == 3);

    assert(*(it + 1) == 6);
    assert(*(1 + it) == 6);
    assert(*(it - 1) == 0);
    assert(it[1] == 6);

    assert(sv.end() - sv.begin() == 3);
    assert(sv.begin() - sv.end() == -3);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
