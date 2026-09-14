//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// End to end traversal of stride_view over the different range categories.

#include <cuda/std/cassert>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"
#include "types.h"

template <class T, class = void>
inline constexpr bool HasData = false;

template <class T>
inline constexpr bool HasData<T, cuda::std::void_t<decltype(cuda::std::declval<T&>().data())>> = true;

// stride_view inherits empty/front/back/operator[] from view_interface, but never data(), because
// the strided iterator is not contiguous even over a contiguous base
static_assert(!cuda::std::ranges::contiguous_range<cuda::std::ranges::stride_view<ContiguousTaggedView>>);
static_assert(!HasData<cuda::std::ranges::stride_view<ContiguousTaggedView>>);

// Walks `sv` forwards and checks that it yields `buffer[0], buffer[stride], ...`.
template <class View>
TEST_FUNC constexpr void check_forward(View&& sv, const int* expected, int expected_size)
{
  int i = 0;
  for (auto&& value : sv)
  {
    assert(i < expected_size);
    assert(value == expected[i]);
    ++i;
  }
  assert(i == expected_size);
}

template <class View>
TEST_FUNC constexpr void check_backward(View&& sv, const int* expected, int expected_size)
{
  auto it = sv.end();
  int i   = expected_size;
  while (it != sv.begin())
  {
    --it;
    --i;
    assert(*it == expected[i]);
  }
  assert(i == 0);
}

TEST_FUNC constexpr bool test()
{
  int buffer[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};

  {
    const int expected[] = {0, 2, 4, 6, 8};
    check_forward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 2), expected, 5);
    check_backward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 2), expected, 5);
    check_forward(
      cuda::std::ranges::stride_view<RandomAccessCommonView>(RandomAccessCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<SizedRandomAccessView>(SizedRandomAccessView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<SizedBidirectionalCommonView>(SizedBidirectionalCommonView{buffer}, 2),
                  expected,
                  5);
    check_backward(
      cuda::std::ranges::stride_view<SizedBidirectionalCommonView>(SizedBidirectionalCommonView{buffer}, 2),
      expected,
      5);
    check_forward(
      cuda::std::ranges::stride_view<BidirectionalCommonView>(BidirectionalCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<ForwardCommonView>(ForwardCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<ForwardNonCommonView>(ForwardNonCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<InputCommonView>(InputCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<SizedInputCommonView>(SizedInputCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<NonSimpleCommonView>(NonSimpleCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<NonConstCommonView>(NonConstCommonView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<MoveOnlyView>(MoveOnlyView{buffer}, 2), expected, 5);
    check_forward(cuda::std::ranges::stride_view<MoveOnlyInputView>(MoveOnlyInputView{buffer}, 2), expected, 5);
  }

  {
    // a stride of one visits every element
    const int expected[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    check_forward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 1), expected, 9);
    check_backward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 1), expected, 9);
  }

  {
    // a stride that does not divide the size evenly
    const int expected[] = {0, 4, 8};
    check_forward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 4), expected, 3);
    check_backward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 4), expected, 3);
    check_forward(cuda::std::ranges::stride_view<InputCommonView>(InputCommonView{buffer}, 4), expected, 3);
  }

  {
    // a stride larger than the range keeps only the first element
    const int expected[] = {0};
    check_forward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 20), expected, 1);
    check_backward(cuda::std::ranges::stride_view<ContiguousCommonView>(ContiguousCommonView{buffer}, 20), expected, 1);
    check_forward(cuda::std::ranges::stride_view<InputCommonView>(InputCommonView{buffer}, 20), expected, 1);
  }

  {
    // an empty range stays empty
    ContiguousCommonView empty{buffer, buffer};
    check_forward(cuda::std::ranges::stride_view<ContiguousCommonView>(empty, 3), buffer, 0);
    check_backward(cuda::std::ranges::stride_view<ContiguousCommonView>(empty, 3), buffer, 0);
  }

  {
    // the members inherited from view_interface, over a stride that leaves a partial last step
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 4);
    assert(!sv.empty());
    assert(static_cast<bool>(sv));
    assert(sv.size() == 3);
    assert(sv.front() == 0);
    // back() walks the last step through operator--, so it only lands on 8 if end() recorded the
    // right number of missing elements
    assert(sv.back() == 8);
    assert(sv[0] == 0);
    assert(sv[1] == 4);
    assert(sv[2] == 8);
  }

  {
    // the same, but with a stride that divides the size evenly, so end() must record no missing
    // elements at all rather than a whole stride's worth
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer}, 3);
    assert(sv.size() == 3);
    assert(sv.front() == 0);
    assert(sv.back() == 6);
    assert(sv[1] == 3);
  }

  {
    cuda::std::ranges::stride_view<ContiguousCommonView> sv(ContiguousCommonView{buffer, buffer}, 4);
    assert(sv.empty());
    assert(!static_cast<bool>(sv));
    assert(sv.size() == 0);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());

  return 0;
}
