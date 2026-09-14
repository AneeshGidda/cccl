//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Checks which range concepts stride_view models.

#include <cuda/std/ranges>

#include "types.h"

// stride_view preserves the category of the underlying range
static_assert(cuda::std::ranges::random_access_range<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(cuda::std::ranges::common_range<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(cuda::std::ranges::sized_range<cuda::std::ranges::stride_view<ContiguousCommonView>>);
static_assert(cuda::std::ranges::view<cuda::std::ranges::stride_view<ContiguousCommonView>>);

static_assert(cuda::std::ranges::bidirectional_range<cuda::std::ranges::stride_view<BidirectionalCommonView>>);
static_assert(!cuda::std::ranges::random_access_range<cuda::std::ranges::stride_view<BidirectionalCommonView>>);
// end() is default_sentinel, which is not the iterator type
static_assert(!cuda::std::ranges::common_range<cuda::std::ranges::stride_view<BidirectionalCommonView>>);

static_assert(cuda::std::ranges::forward_range<cuda::std::ranges::stride_view<ForwardCommonView>>);
static_assert(!cuda::std::ranges::bidirectional_range<cuda::std::ranges::stride_view<ForwardCommonView>>);
static_assert(cuda::std::ranges::common_range<cuda::std::ranges::stride_view<ForwardCommonView>>);

static_assert(cuda::std::ranges::input_range<cuda::std::ranges::stride_view<InputCommonView>>);
static_assert(!cuda::std::ranges::forward_range<cuda::std::ranges::stride_view<InputCommonView>>);

static_assert(cuda::std::ranges::input_range<cuda::std::ranges::stride_view<MoveOnlyInputView>>);
static_assert(!cuda::std::ranges::forward_range<cuda::std::ranges::stride_view<MoveOnlyInputView>>);
static_assert(!cuda::std::ranges::common_range<cuda::std::ranges::stride_view<MoveOnlyInputView>>);

// a bidirectional base is only common when it is sized, because that is what lets end() compute
// `missing` up front rather than falling back to default_sentinel
static_assert(cuda::std::ranges::common_range<cuda::std::ranges::stride_view<SizedBidirectionalCommonView>>);
static_assert(!cuda::std::ranges::random_access_range<cuda::std::ranges::stride_view<SizedBidirectionalCommonView>>);
static_assert(cuda::std::ranges::sized_range<cuda::std::ranges::stride_view<SizedBidirectionalCommonView>>);

// sizedness follows the underlying view, independently of commonness
static_assert(!cuda::std::ranges::sized_range<cuda::std::ranges::stride_view<ForwardCommonView>>);
static_assert(cuda::std::ranges::sized_range<cuda::std::ranges::stride_view<SizedRandomAccessView>>);
static_assert(!cuda::std::ranges::common_range<cuda::std::ranges::stride_view<SizedRandomAccessView>>);

// [ranges.syn]: borrowedness follows the underlying view, because the iterator caches
// `end_` and `stride_` instead of pointing back at the stride_view
static_assert(!cuda::std::ranges::borrowed_range<ContiguousCommonView>);
static_assert(!cuda::std::ranges::borrowed_range<cuda::std::ranges::stride_view<ContiguousCommonView>>);

static_assert(cuda::std::ranges::borrowed_range<cuda::std::ranges::subrange<int*>>);
static_assert(cuda::std::ranges::borrowed_range<cuda::std::ranges::stride_view<cuda::std::ranges::subrange<int*>>>);

// const-qualified conformance follows the underlying view
static_assert(cuda::std::ranges::random_access_range<const cuda::std::ranges::stride_view<NonSimpleCommonView>>);
static_assert(!cuda::std::ranges::range<const cuda::std::ranges::stride_view<NonConstCommonView>>);

int main(int, char**)
{
  return 0;
}
