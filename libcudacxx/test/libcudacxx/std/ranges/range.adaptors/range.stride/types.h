//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_STRIDE_TYPES_H
#define TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_STRIDE_TYPES_H

#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/utility>

#include "test_iterators.h"
#include "test_macros.h"
#include "test_range.h"

// A view over `[begin_, end_)` that hands out `Iter`/`Sent` from both `begin`/`end` and their `const` overloads.
template <class Iter, class Sent = Iter>
struct BufferView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit BufferView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr BufferView(int* first, int* last)
      : begin_(first)
      , end_(last)
  {}

  TEST_FUNC constexpr Iter begin() const
  {
    return Iter(begin_);
  }

  TEST_FUNC constexpr Sent end() const
  {
    return Sent(Iter(end_));
  }
};

// `common_range && sized_range && random_access_range`, and a `simple-view`
using ContiguousCommonView = BufferView<int*>;
static_assert(cuda::std::ranges::random_access_range<ContiguousCommonView>);
static_assert(cuda::std::ranges::common_range<ContiguousCommonView>);
static_assert(cuda::std::ranges::sized_range<ContiguousCommonView>);
static_assert(simple_view<ContiguousCommonView>);

// `contiguous_range`, to exercise the cap of `iterator_category` at `random_access_iterator_tag`
using ContiguousTaggedView = BufferView<contiguous_iterator<int*>>;
static_assert(cuda::std::ranges::contiguous_range<ContiguousTaggedView>);

// `common_range && sized_range && random_access_range`, through wrapped iterators
using RandomAccessIter       = random_access_iterator<int*>;
using RandomAccessCommonView = BufferView<RandomAccessIter>;
static_assert(cuda::std::ranges::random_access_range<RandomAccessCommonView>);
static_assert(cuda::std::ranges::common_range<RandomAccessCommonView>);
static_assert(cuda::std::ranges::sized_range<RandomAccessCommonView>);

// `sized_range && random_access_range`, but not a `common_range`
using SizedRandomAccessView = BufferView<RandomAccessIter, sized_sentinel<RandomAccessIter>>;
static_assert(cuda::std::ranges::random_access_range<SizedRandomAccessView>);
static_assert(!cuda::std::ranges::common_range<SizedRandomAccessView>);
static_assert(cuda::std::ranges::sized_range<SizedRandomAccessView>);

// `bidirectional_range`, `common_range`, but not `sized_range` nor `random_access_range`
using BidirectionalIter       = bidirectional_iterator<int*>;
using BidirectionalCommonView = BufferView<BidirectionalIter>;
static_assert(cuda::std::ranges::bidirectional_range<BidirectionalCommonView>);
static_assert(!cuda::std::ranges::random_access_range<BidirectionalCommonView>);
static_assert(cuda::std::ranges::common_range<BidirectionalCommonView>);
static_assert(!cuda::std::ranges::sized_range<BidirectionalCommonView>);

// `common_range && sized_range && bidirectional_range`, but not `random_access_range`
struct SizedBidirectionalCommonView : BufferView<BidirectionalIter>
{
  // NVRTC cannot handle inherited constructors, see nvbug 3961621
  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit SizedBidirectionalCommonView(int (&buffer)[N])
      : BufferView<BidirectionalIter>(buffer)
  {}

  TEST_FUNC constexpr cuda::std::size_t size() const
  {
    return static_cast<cuda::std::size_t>(end_ - begin_);
  }
};
static_assert(cuda::std::ranges::bidirectional_range<SizedBidirectionalCommonView>);
static_assert(!cuda::std::ranges::random_access_range<SizedBidirectionalCommonView>);
static_assert(cuda::std::ranges::common_range<SizedBidirectionalCommonView>);
static_assert(cuda::std::ranges::sized_range<SizedBidirectionalCommonView>);

// A `bidirectional_iterator` whose `difference_type` is narrower than `int`, so that the
// subexpressions in `end()` and `size()` integer-promote and have to be converted back
struct NarrowDiffIter
{
  int* it_ = nullptr;

  using value_type       = int;
  using difference_type  = short;
  using iterator_concept = cuda::std::bidirectional_iterator_tag;

  NarrowDiffIter() = default;
  TEST_FUNC constexpr explicit NarrowDiffIter(int* it)
      : it_(it)
  {}

  TEST_FUNC constexpr int& operator*() const
  {
    return *it_;
  }

  TEST_FUNC constexpr NarrowDiffIter& operator++()
  {
    ++it_;
    return *this;
  }

  TEST_FUNC constexpr NarrowDiffIter operator++(int)
  {
    NarrowDiffIter tmp = *this;
    ++it_;
    return tmp;
  }

  TEST_FUNC constexpr NarrowDiffIter& operator--()
  {
    --it_;
    return *this;
  }

  TEST_FUNC constexpr NarrowDiffIter operator--(int)
  {
    NarrowDiffIter tmp = *this;
    --it_;
    return tmp;
  }

  TEST_FUNC friend constexpr bool operator==(const NarrowDiffIter& lhs, const NarrowDiffIter& rhs)
  {
    return lhs.it_ == rhs.it_;
  }

  TEST_FUNC friend constexpr bool operator!=(const NarrowDiffIter& lhs, const NarrowDiffIter& rhs)
  {
    return lhs.it_ != rhs.it_;
  }
};
static_assert(cuda::std::bidirectional_iterator<NarrowDiffIter>);
static_assert(cuda::std::same_as<cuda::std::iter_difference_t<NarrowDiffIter>, short>);
static_assert(cuda::std::same_as<typename cuda::std::iterator_traits<NarrowDiffIter>::iterator_category,
                                 cuda::std::bidirectional_iterator_tag>);

// `common_range && sized_range && bidirectional_range`, so `end()` takes its first branch and has
// to compute `missing` in the narrow `difference_type`
struct NarrowDiffCommonView : BufferView<NarrowDiffIter>
{
  // NVRTC cannot handle inherited constructors, see nvbug 3961621
  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit NarrowDiffCommonView(int (&buffer)[N])
      : BufferView<NarrowDiffIter>(buffer)
  {}

  TEST_FUNC constexpr cuda::std::size_t size() const
  {
    return static_cast<cuda::std::size_t>(end_ - begin_);
  }
};
static_assert(cuda::std::ranges::bidirectional_range<NarrowDiffCommonView>);
static_assert(cuda::std::ranges::common_range<NarrowDiffCommonView>);
static_assert(cuda::std::ranges::sized_range<NarrowDiffCommonView>);
static_assert(cuda::std::same_as<cuda::std::ranges::range_difference_t<NarrowDiffCommonView>, short>);

// `common_range && forward_range`, but neither `sized_range` nor `bidirectional_range`
using ForwardIter       = forward_iterator<int*>;
using ForwardCommonView = BufferView<ForwardIter>;
static_assert(cuda::std::ranges::forward_range<ForwardCommonView>);
static_assert(!cuda::std::ranges::bidirectional_range<ForwardCommonView>);
static_assert(cuda::std::ranges::common_range<ForwardCommonView>);
static_assert(!cuda::std::ranges::sized_range<ForwardCommonView>);

// `forward_range`, but not a `common_range`
using ForwardNonCommonView = BufferView<ForwardIter, sentinel_wrapper<ForwardIter>>;
static_assert(cuda::std::ranges::forward_range<ForwardNonCommonView>);
static_assert(!cuda::std::ranges::common_range<ForwardNonCommonView>);
static_assert(!cuda::std::ranges::sized_range<ForwardNonCommonView>);

// `common_range`, but only an `input_range`
using InputIter       = common_input_iterator<int*>;
using InputCommonView = BufferView<InputIter>;
static_assert(cuda::std::ranges::input_range<InputCommonView>);
static_assert(!cuda::std::ranges::forward_range<InputCommonView>);
static_assert(cuda::std::ranges::common_range<InputCommonView>);

// An `input_iterator` that is its own `sized_sentinel`, to cover the non-`forward_range` `operator-`
struct SizedInputIter
{
  int* it_;

  using value_type       = int;
  using difference_type  = cuda::std::ptrdiff_t;
  using iterator_concept = cuda::std::input_iterator_tag;

  SizedInputIter() = default;
  TEST_FUNC constexpr explicit SizedInputIter(int* it)
      : it_(it)
  {}

  TEST_FUNC constexpr int& operator*() const
  {
    return *it_;
  }

  TEST_FUNC constexpr SizedInputIter& operator++()
  {
    ++it_;
    return *this;
  }

  TEST_FUNC constexpr void operator++(int)
  {
    ++it_;
  }

  TEST_FUNC friend constexpr bool operator==(const SizedInputIter& lhs, const SizedInputIter& rhs)
  {
    return lhs.it_ == rhs.it_;
  }

  TEST_FUNC friend constexpr bool operator!=(const SizedInputIter& lhs, const SizedInputIter& rhs)
  {
    return lhs.it_ != rhs.it_;
  }

  TEST_FUNC friend constexpr difference_type operator-(const SizedInputIter& lhs, const SizedInputIter& rhs)
  {
    return lhs.it_ - rhs.it_;
  }

  TEST_FUNC friend constexpr int* base(const SizedInputIter& i)
  {
    return i.it_;
  }
};
static_assert(cuda::std::input_iterator<SizedInputIter>);
static_assert(!cuda::std::forward_iterator<SizedInputIter>);
static_assert(cuda::std::sized_sentinel_for<SizedInputIter, SizedInputIter>);

using SizedInputCommonView = BufferView<SizedInputIter>;
static_assert(cuda::std::ranges::input_range<SizedInputCommonView>);
static_assert(!cuda::std::ranges::forward_range<SizedInputCommonView>);
static_assert(cuda::std::ranges::common_range<SizedInputCommonView>);

// A single pass view whose iterator is move-only and not `equality_comparable`, to pin the
// constraints that only a C++20 input iterator can express
using MoveOnlyInputIter = cpp20_input_iterator<int*>;
using MoveOnlyInputView = BufferView<MoveOnlyInputIter, sentinel_wrapper<MoveOnlyInputIter>>;
static_assert(!cuda::std::copyable<MoveOnlyInputIter>);
static_assert(!cuda::std::equality_comparable<MoveOnlyInputIter>);
static_assert(cuda::std::ranges::input_range<MoveOnlyInputView>);
static_assert(!cuda::std::ranges::forward_range<MoveOnlyInputView>);
static_assert(!cuda::std::ranges::common_range<MoveOnlyInputView>);

// A `forward_iterator` with its own `iter_move` and `iter_swap`, neither of which is `noexcept`.
// `iter_move` reports a value that plain dereferencing never would, and `iter_swap` marks both
// elements, so both pin that `stride_view` forwards to the customizations instead of falling back
// to `cuda::std::move(*i)` and a plain swap.
struct CustomizedIter
{
  int* it_ = nullptr;

  using value_type       = int;
  using difference_type  = cuda::std::ptrdiff_t;
  using iterator_concept = cuda::std::forward_iterator_tag;

  CustomizedIter() = default;
  TEST_FUNC constexpr explicit CustomizedIter(int* it)
      : it_(it)
  {}

  TEST_FUNC constexpr int& operator*() const
  {
    return *it_;
  }

  TEST_FUNC constexpr CustomizedIter& operator++()
  {
    ++it_;
    return *this;
  }

  TEST_FUNC constexpr CustomizedIter operator++(int)
  {
    CustomizedIter tmp = *this;
    ++it_;
    return tmp;
  }

  TEST_FUNC friend constexpr bool operator==(const CustomizedIter& lhs, const CustomizedIter& rhs)
  {
    return lhs.it_ == rhs.it_;
  }

  TEST_FUNC friend constexpr bool operator!=(const CustomizedIter& lhs, const CustomizedIter& rhs)
  {
    return lhs.it_ != rhs.it_;
  }

  TEST_FUNC friend constexpr int iter_move(const CustomizedIter& i) noexcept(false)
  {
    return *i.it_ + 100;
  }

  TEST_FUNC friend constexpr void iter_swap(const CustomizedIter& lhs, const CustomizedIter& rhs) noexcept(false)
  {
    int tmp  = *lhs.it_;
    *lhs.it_ = *rhs.it_ + 10;
    *rhs.it_ = tmp + 10;
  }
};
static_assert(cuda::std::forward_iterator<CustomizedIter>);
static_assert(cuda::std::same_as<cuda::std::iter_rvalue_reference_t<CustomizedIter>, int>);
static_assert(!noexcept(cuda::std::ranges::iter_move(cuda::std::declval<const CustomizedIter&>())));
static_assert(cuda::std::indirectly_swappable<CustomizedIter>);

using CustomizedCommonView = BufferView<CustomizedIter>;
static_assert(cuda::std::ranges::forward_range<CustomizedCommonView>);
static_assert(cuda::std::ranges::common_range<CustomizedCommonView>);

// A view whose `const` and non-`const` iterators differ, so it is not a `simple-view`
struct NonSimpleCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit NonSimpleCommonView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr int* begin()
  {
    return begin_;
  }
  TEST_FUNC constexpr const int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    return end_;
  }
  TEST_FUNC constexpr const int* end() const
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::random_access_range<NonSimpleCommonView>);
static_assert(cuda::std::ranges::random_access_range<const NonSimpleCommonView>);
static_assert(!simple_view<NonSimpleCommonView>);

// A view that is not a range when `const`-qualified
struct NonConstCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit NonConstCommonView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr int* begin()
  {
    return begin_;
  }
  TEST_FUNC constexpr int* end()
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::random_access_range<NonConstCommonView>);
static_assert(!cuda::std::ranges::range<const NonConstCommonView>);

// `common_range && forward_range`, with no `const` overloads, to reach the second `end()` branch non-`const`
struct NonConstForwardCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit NonConstForwardCommonView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr ForwardIter begin()
  {
    return ForwardIter(begin_);
  }

  TEST_FUNC constexpr ForwardIter end()
  {
    return ForwardIter(end_);
  }
};
static_assert(cuda::std::ranges::forward_range<NonConstForwardCommonView>);
static_assert(!cuda::std::ranges::bidirectional_range<NonConstForwardCommonView>);
static_assert(cuda::std::ranges::common_range<NonConstForwardCommonView>);
static_assert(!cuda::std::ranges::sized_range<NonConstForwardCommonView>);
static_assert(!cuda::std::ranges::range<const NonConstForwardCommonView>);

// `common_range && bidirectional_range` but not `sized_range`, with no `const` overloads,
// to reach the third `end()` branch non-`const`
struct NonConstBidirectionalCommonView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit NonConstBidirectionalCommonView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr BidirectionalIter begin()
  {
    return BidirectionalIter(begin_);
  }

  TEST_FUNC constexpr BidirectionalIter end()
  {
    return BidirectionalIter(end_);
  }
};
static_assert(cuda::std::ranges::bidirectional_range<NonConstBidirectionalCommonView>);
static_assert(cuda::std::ranges::common_range<NonConstBidirectionalCommonView>);
static_assert(!cuda::std::ranges::sized_range<NonConstBidirectionalCommonView>);
static_assert(!cuda::std::ranges::range<const NonConstBidirectionalCommonView>);

// A move-only, non-common, unsized view
struct MoveOnlyView : cuda::std::ranges::view_base
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit MoveOnlyView(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  MoveOnlyView(MoveOnlyView&&)            = default;
  MoveOnlyView& operator=(MoveOnlyView&&) = default;

  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }
  TEST_FUNC constexpr sentinel_wrapper<int*> end() const
  {
    return sentinel_wrapper<int*>{end_};
  }
};
static_assert(cuda::std::ranges::view<MoveOnlyView>);
static_assert(!cuda::std::copyable<MoveOnlyView>);

// A range that is not a `view`, so `views::all_t` wraps it in an `owning_view` when it is passed
// as an rvalue, and in a `ref_view` when it is passed as an lvalue
struct Container
{
  int* begin_;
  int* end_;

  template <cuda::std::size_t N>
  TEST_FUNC constexpr explicit Container(int (&buffer)[N])
      : begin_(buffer)
      , end_(buffer + N)
  {}

  TEST_FUNC constexpr int* begin() const
  {
    return begin_;
  }

  TEST_FUNC constexpr int* end() const
  {
    return end_;
  }
};
static_assert(cuda::std::ranges::random_access_range<Container>);
static_assert(cuda::std::ranges::common_range<Container>);
static_assert(!cuda::std::ranges::view<Container>);
static_assert(cuda::std::ranges::viewable_range<Container>);

#endif // TEST_STD_RANGES_RANGE_ADAPTORS_RANGE_STRIDE_TYPES_H
