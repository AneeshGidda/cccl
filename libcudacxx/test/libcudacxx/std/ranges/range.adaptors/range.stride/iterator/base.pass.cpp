//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// constexpr iterator_t<Base> base() &&;
// constexpr const iterator_t<Base>& base() const & noexcept;

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "../types.h"
#include "test_macros.h"

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);

    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(it.base()), int* const&>);
    static_assert(noexcept(it.base()));
    assert(it.base() == buffer);

    ++it;
    static_assert(cuda::std::same_as<decltype(cuda::std::move(it).base()), int*>);
    assert(cuda::std::move(it).base() == buffer + 3);
  }

  {
    // reach the mutable `iterator<false>` through a non-`simple-view`
    cuda::std::ranges::stride_view<NonSimpleCommonView> sv(NonSimpleCommonView{buffer}, 3);

    auto it = sv.begin();
    static_assert(cuda::std::same_as<decltype(it.base()), int* const&>);
    static_assert(noexcept(it.base()));
    assert(it.base() == buffer);

    ++it;
    static_assert(cuda::std::same_as<decltype(cuda::std::move(it).base()), int*>);
    assert(cuda::std::move(it).base() == buffer + 3);

    auto cit = cuda::std::as_const(sv).begin();
    static_assert(cuda::std::same_as<decltype(cit.base()), const int* const&>);
    assert(cit.base() == buffer);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
