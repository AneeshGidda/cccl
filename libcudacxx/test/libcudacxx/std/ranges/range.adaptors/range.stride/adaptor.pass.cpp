//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// cuda::std::views::stride

#include <cuda/std/cassert>
#include <cuda/std/concepts>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class... Args>
_CCCL_CONCEPT HasStride =
  _CCCL_REQUIRES_EXPR((variadic Args))(void(cuda::std::views::stride(cuda::std::declval<Args>()...)));

template <class View, class T>
_CCCL_CONCEPT CanBePiped =
  _CCCL_REQUIRES_EXPR((View, T), View&& view, T&& t)((cuda::std::forward<View>(view) | cuda::std::forward<T>(t)));

using Closure = decltype(cuda::std::views::stride(2));

static_assert(HasStride<ContiguousCommonView, int>);
// a non-range first argument is rejected
static_assert(!HasStride<int, int>);
// the stride must be convertible to the difference type
static_assert(!HasStride<ContiguousCommonView, ContiguousCommonView>);

static_assert(HasStride<Container, int>);
static_assert(CanBePiped<ContiguousCommonView, Closure>);
static_assert(CanBePiped<int (&)[8], Closure>);
static_assert(CanBePiped<Container, Closure>);
// only ranges can be piped into the closure
static_assert(!CanBePiped<int, Closure>);
// an rvalue array is not a `viewable_range`
static_assert(!CanBePiped<int (&&)[8], Closure>);
// building the closure only has to store the stride, so it does not throw
static_assert(noexcept(cuda::std::views::stride(2)));

static_assert(cuda::std::same_as<decltype(cuda::std::views::stride), decltype(cuda::std::ranges::views::stride)>);

TEST_FUNC constexpr bool test()
{
  int buffer[8] = {0, 1, 2, 3, 4, 5, 6, 7};

  {
    // views::stride(E, N) is stride_view(E, N)
    auto sv = cuda::std::views::stride(ContiguousCommonView{buffer}, 3);
    static_assert(cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<ContiguousCommonView>>);
    assert(sv.stride() == 3);
    assert(sv.size() == 3);
  }

  {
    // the adaptor wraps a non-view range in a ref_view
    auto sv = cuda::std::views::stride(buffer, 3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::ref_view<int[8]>>>);
    assert(sv.size() == 3);
  }

  {
    // an rvalue non-view range is wrapped in an owning_view
    auto sv = cuda::std::views::stride(Container{buffer}, 3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::owning_view<Container>>>);
    assert(sv.size() == 3);
    assert(*sv.begin() == 0);
    assert(sv.back() == 6);
  }

  {
    // the same through the pipe syntax
    auto sv = Container{buffer} | cuda::std::views::stride(3);
    static_assert(
      cuda::std::same_as<decltype(sv), cuda::std::ranges::stride_view<cuda::std::ranges::owning_view<Container>>>);
    assert(sv.size() == 3);
    assert(*sv.begin() == 0);
  }

  {
    // the partially applied form is a range adaptor closure
    auto sv = buffer | cuda::std::views::stride(2);
    assert(sv.size() == 4);
    int expected[] = {0, 2, 4, 6};
    int i          = 0;
    for (auto&& x : sv)
    {
      assert(x == expected[i++]);
    }
    assert(i == 4);
  }

  {
    // closures compose
    auto adaptor = cuda::std::views::stride(2) | cuda::std::views::stride(2);
    auto sv      = buffer | adaptor;
    assert(sv.size() == 2);
    assert(*sv.begin() == 0);
    assert(*cuda::std::ranges::next(sv.begin()) == 4);
  }

  {
    // the closure is reusable, and does not consume its stride
    auto closure = cuda::std::views::stride(2);
    auto sv      = buffer | closure;
    assert(sv.size() == 4);
    assert(*sv.begin() == 0);

    int other[6] = {10, 11, 12, 13, 14, 15};
    auto sv2     = other | closure;
    assert(sv2.size() == 3);
    assert(*sv2.begin() == 10);
  }

  {
    // and interoperate with other adaptors
    auto sv = buffer | cuda::std::views::drop(1) | cuda::std::views::stride(3);
    assert(sv.size() == 3);
    assert(*sv.begin() == 1);
  }

  return true;
}

int main(int, char**)
{
  test();
// `views::stride` wraps a non-view range in a `ref_view`, whose constructor calls
// `cuda::std::addressof`, which is not a constant expression without the builtin
#if defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF

  return 0;
}
