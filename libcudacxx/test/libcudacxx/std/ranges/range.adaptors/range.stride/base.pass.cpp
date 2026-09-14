//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr V base() const & requires copy_constructible<V>;
// constexpr V base() &&;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class T>
_CCCL_CONCEPT HasBase = _CCCL_REQUIRES_EXPR((T), T&& t)(void(cuda::std::forward<T>(t).base()));

static_assert(HasBase<cuda::std::ranges::stride_view<ContiguousCommonView>&>);
static_assert(HasBase<const cuda::std::ranges::stride_view<ContiguousCommonView>&>);
static_assert(HasBase<cuda::std::ranges::stride_view<ContiguousCommonView>&&>);

// base() const& is constrained on copy_constructible<V>
static_assert(!HasBase<const cuda::std::ranges::stride_view<MoveOnlyView>&>);
static_assert(HasBase<cuda::std::ranges::stride_view<MoveOnlyView>&&>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 2);
    assert(sv.base().begin_ == buffer);
    static_assert(cuda::std::same_as<decltype(sv.base()), ContiguousCommonView>);
  }

  {
    const cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 2);
    assert(sv.base().begin_ == buffer);
    static_assert(cuda::std::same_as<decltype(sv.base()), ContiguousCommonView>);
  }

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 2);
    assert(cuda::std::move(sv).base().begin_ == buffer);
    static_assert(cuda::std::same_as<decltype(cuda::std::move(sv).base()), ContiguousCommonView>);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
