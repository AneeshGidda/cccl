//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr auto begin() requires (!simple-view<V>);
// constexpr auto begin() const requires range<const V>;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasBegin = _CCCL_REQUIRES_EXPR((T), T& t)(void(t.begin()));

template <class T>
_CCCL_CONCEPT HasConstBegin = _CCCL_REQUIRES_EXPR((T), const T& ct)(void(ct.begin()));

template <class T>
using BeginType = decltype(cuda::std::declval<T&>().begin());

template <class T>
using ConstBeginType = decltype(cuda::std::declval<const T&>().begin());

// simple-view<V>, so only the const overload participates and both spellings select it
static_assert(HasBegin<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(HasConstBegin<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(cuda::std::same_as<BeginType<cuda::std::ranges::stride_view<ContiguousCommonView>>,
                                 ConstBeginType<cuda::std::ranges::stride_view<ContiguousCommonView>>>);

// !simple-view<V> and range<const V>, so both overloads participate
static_assert(HasBegin<cuda::std::ranges::stride_view<NonSimpleCommonView>>);
static_assert(HasConstBegin<cuda::std::ranges::stride_view<NonSimpleCommonView>>);

// !range<const V>, so only the non-const overload participates
static_assert(HasBegin<cuda::std::ranges::stride_view<NonConstCommonView>>);
static_assert(!HasConstBegin<cuda::std::ranges::stride_view<NonConstCommonView>>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    assert(*sv.begin() == 0);
    assert(sv.begin().base() == buffer);
    assert(sv.begin() == cuda::std::as_const(sv).begin());
  }

  {
    // the const and non-const iterators are distinct types, but compare equal
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);
    static_assert(!cuda::std::same_as<decltype(sv.begin()), decltype(cuda::std::as_const(sv).begin())>);
    assert(*sv.begin() == 0);
    assert(*cuda::std::as_const(sv).begin() == 0);
    assert(sv.begin() == cuda::std::as_const(sv).begin());
  }

  {
    // begin() does not depend on the stride
    cuda::std::ranges::stride_view<InputCommonView> sv(InputCommonView{buffer}, 5);
    assert(*sv.begin() == 0);
  }

  {
    ContiguousCommonView empty{buffer, buffer};
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(empty, 2);
    assert(sv.begin() == sv.end());
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
