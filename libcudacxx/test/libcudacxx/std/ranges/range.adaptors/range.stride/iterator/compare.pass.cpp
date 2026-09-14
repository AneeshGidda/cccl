//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// friend constexpr bool operator==(const iterator& x, default_sentinel_t);
// friend constexpr bool operator==(const iterator& x, const iterator& y);
// friend constexpr bool operator<(const iterator& x, const iterator& y);
// friend constexpr bool operator>(const iterator& x, const iterator& y);
// friend constexpr bool operator<=(const iterator& x, const iterator& y);
// friend constexpr bool operator>=(const iterator& x, const iterator& y);
// friend constexpr auto operator<=>(const iterator& x, const iterator& y);

#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_macros.h"

template <class T>
_CCCL_CONCEPT HasLess = _CCCL_REQUIRES_EXPR((T), T& t)(void(t < t));

using ForwardIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ForwardCommonView>>;
using RandomIterator  = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ContiguousCommonView>>;

static_assert(!HasLess<ForwardIterator>);
static_assert(HasLess<RandomIterator>);

template <class T>
_CCCL_CONCEPT HasEqual = _CCCL_REQUIRES_EXPR((T), T& t)(void(t == t));

// operator== needs an equality_comparable underlying iterator, which a single pass C++20 input
// iterator need not be
using MoveOnlyInputIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<MoveOnlyInputView>>;
static_assert(HasEqual<ForwardIterator>);
static_assert(HasEqual<RandomIterator>);
static_assert(!HasEqual<MoveOnlyInputIterator>);

// comparing against default_sentinel stays available, since it only needs the cached end
static_assert(cuda::std::sentinel_for<cuda::std::default_sentinel_t, MoveOnlyInputIterator>);

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
template <class T>
_CCCL_CONCEPT HasSpaceship = _CCCL_REQUIRES_EXPR((T), T& t)(void(t <=> t));

// operator<=> needs a three_way_comparable underlying iterator, not just random access
using WrappedRandomIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<RandomAccessCommonView>>;
static_assert(HasLess<WrappedRandomIterator>);
static_assert(HasSpaceship<RandomIterator>);
static_assert(!HasSpaceship<WrappedRandomIterator>);
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = sv.begin();
    ++it2;

    assert(it1 == it1);
    assert(!(it1 == it2));
    assert(it1 != it2);

    assert(it1 < it2);
    assert(it2 > it1);
    assert(it1 <= it2);
    assert(it1 <= it1);
    assert(it2 >= it1);
    assert(it2 >= it2);
    assert(!(it2 < it1));
  }

  {
    // comparisons against default_sentinel only look at the underlying position
    cuda::std::ranges::stride_view<SizedRandomAccessView> sv(SizedRandomAccessView{buffer}, 3);
    auto it = sv.begin();
    assert(it != cuda::std::default_sentinel);
    assert(cuda::std::default_sentinel != it);
    it += 3;
    assert(it == cuda::std::default_sentinel);
    assert(cuda::std::default_sentinel == it);
  }

  {
    // an input range only provides equality
    cuda::std::ranges::stride_view<InputCommonView> sv(InputCommonView{buffer}, 3);
    auto it = sv.begin();
    assert(it == sv.begin());
    ++it;
    assert(it != sv.begin());
  }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = cuda::std::ranges::next(sv.begin());
    assert((it1 <=> it2) == cuda::std::strong_ordering::less);
    assert((it2 <=> it1) == cuda::std::strong_ordering::greater);
    assert((it1 <=> it1) == cuda::std::strong_ordering::equal);
  }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

  {
    // the relational operators on the mutable `iterator<false>` of a non-`simple-view`
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    auto it1 = sv.begin();
    auto it2 = cuda::std::ranges::next(sv.begin());

    assert(it1 == it1);
    assert(it1 != it2);
    assert(it1 < it2);
    assert(it2 > it1);
    assert(it1 <= it2);
    assert(it1 <= it1);
    assert(it2 >= it1);
    assert(it2 >= it2);
    assert(!(it2 < it1));
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
