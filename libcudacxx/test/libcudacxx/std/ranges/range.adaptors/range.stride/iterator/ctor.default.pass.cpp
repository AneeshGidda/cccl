//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// iterator() requires default_initializable<iterator_t<Base>> = default;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/ranges>

#include "../types.h"
#include "test_iterators.h"
#include "test_macros.h"

// an iterator that cannot be default constructed
struct NonDefaultConstructibleIter
{
  int* it_;

  using value_type        = int;
  using difference_type   = cuda::std::ptrdiff_t;
  using iterator_concept  = cuda::std::forward_iterator_tag;
  using iterator_category = cuda::std::forward_iterator_tag;

  NonDefaultConstructibleIter() = delete;
  TEST_FUNC constexpr explicit NonDefaultConstructibleIter(int* it)
      : it_(it)
  {}

  TEST_FUNC constexpr int& operator*() const
  {
    return *it_;
  }
  TEST_FUNC constexpr NonDefaultConstructibleIter& operator++()
  {
    ++it_;
    return *this;
  }
  TEST_FUNC constexpr NonDefaultConstructibleIter operator++(int)
  {
    auto tmp = *this;
    ++it_;
    return tmp;
  }
  TEST_FUNC friend constexpr bool
  operator==(const NonDefaultConstructibleIter& lhs, const NonDefaultConstructibleIter& rhs)
  {
    return lhs.it_ == rhs.it_;
  }
  TEST_FUNC friend constexpr bool
  operator!=(const NonDefaultConstructibleIter& lhs, const NonDefaultConstructibleIter& rhs)
  {
    return lhs.it_ != rhs.it_;
  }
  TEST_FUNC friend constexpr int* base(const NonDefaultConstructibleIter& i)
  {
    return i.it_;
  }
};

// the sentinel still has to be semiregular, so it is wrapped separately
using NonDefaultConstructibleView =
  BufferView<NonDefaultConstructibleIter, sentinel_wrapper<NonDefaultConstructibleIter>>;

static_assert(
  cuda::std::default_initializable<cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ContiguousCommonView>>>);
static_assert(
  cuda::std::default_initializable<cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<NonSimpleCommonView>>>);
static_assert(cuda::std::default_initializable<
              cuda::std::ranges::iterator_t<const cuda::std::ranges::stride_view<NonSimpleCommonView>>>);
static_assert(!cuda::std::default_initializable<
              cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<NonDefaultConstructibleView>>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  using StrideIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<ContiguousCommonView>>;

  {
    StrideIterator it{};
    assert(it.base() == nullptr);
    assert(it == StrideIterator{});
  }

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 2);
    StrideIterator it{};
    it = sv.begin();
    assert(it == sv.begin());
    assert(*it == 0);
  }

  {
    // the mutable `iterator<false>` of a non-`simple-view`
    using StrideView              = cuda::std::ranges::stride_view<NonSimpleCommonView>;
    using NonSimpleStrideIterator = cuda::std::ranges::iterator_t<StrideView>;

    NonSimpleStrideIterator it{};
    assert(it.base() == nullptr);
    assert(it == NonSimpleStrideIterator{});

    StrideView sv(NonSimpleCommonView{buffer}, 2);
    it = sv.begin();
    assert(it == sv.begin());
    assert(*it == 0);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
