//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// Iterator traits and member typedefs in stride_view::<iterator>.

#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "../types.h"

template <class View>
using StrideIterator = cuda::std::ranges::iterator_t<cuda::std::ranges::stride_view<View>>;

template <class View>
using ConstStrideIterator = cuda::std::ranges::iterator_t<const cuda::std::ranges::stride_view<View>>;

template <class T, class = void>
inline constexpr bool HasIteratorCategory = false;

template <class T>
inline constexpr bool HasIteratorCategory<T, cuda::std::void_t<typename T::iterator_category>> = true;

// value_type and difference_type come from the underlying range
static_assert(cuda::std::same_as<StrideIterator<ContiguousCommonView>::value_type, int>);
static_assert(cuda::std::same_as<StrideIterator<ContiguousCommonView>::difference_type, cuda::std::ptrdiff_t>);

// iterator_concept follows the underlying range
static_assert(
  cuda::std::same_as<StrideIterator<ContiguousCommonView>::iterator_concept, cuda::std::random_access_iterator_tag>);
static_assert(
  cuda::std::same_as<StrideIterator<BidirectionalCommonView>::iterator_concept, cuda::std::bidirectional_iterator_tag>);
static_assert(cuda::std::same_as<StrideIterator<ForwardCommonView>::iterator_concept, cuda::std::forward_iterator_tag>);
static_assert(cuda::std::same_as<StrideIterator<InputCommonView>::iterator_concept, cuda::std::input_iterator_tag>);

// iterator_category is only present for forward ranges
static_assert(!HasIteratorCategory<StrideIterator<InputCommonView>>);
static_assert(HasIteratorCategory<StrideIterator<ForwardCommonView>>);

// a contiguous underlying category is capped at random_access_iterator_tag
static_assert(
  cuda::std::same_as<cuda::std::iterator_traits<cuda::std::ranges::iterator_t<ContiguousTaggedView>>::iterator_category,
                     cuda::std::contiguous_iterator_tag>);
static_assert(
  cuda::std::same_as<StrideIterator<ContiguousTaggedView>::iterator_category, cuda::std::random_access_iterator_tag>);

// every weaker category is passed through unchanged
static_assert(
  cuda::std::same_as<StrideIterator<ContiguousCommonView>::iterator_category, cuda::std::random_access_iterator_tag>);
static_assert(
  cuda::std::same_as<StrideIterator<BidirectionalCommonView>::iterator_category, cuda::std::bidirectional_iterator_tag>);
static_assert(cuda::std::same_as<StrideIterator<ForwardCommonView>::iterator_category, cuda::std::forward_iterator_tag>);

// the iterator models the concept its iterator_concept advertises
static_assert(cuda::std::random_access_iterator<StrideIterator<ContiguousCommonView>>);
static_assert(cuda::std::bidirectional_iterator<StrideIterator<BidirectionalCommonView>>);
static_assert(!cuda::std::random_access_iterator<StrideIterator<BidirectionalCommonView>>);
static_assert(cuda::std::forward_iterator<StrideIterator<ForwardCommonView>>);
static_assert(!cuda::std::bidirectional_iterator<StrideIterator<ForwardCommonView>>);
static_assert(cuda::std::input_iterator<StrideIterator<InputCommonView>>);
static_assert(!cuda::std::forward_iterator<StrideIterator<InputCommonView>>);

// the `const` iterator of a non-`simple-view` reports the same member types, even though its
// underlying iterator is `const int*`
static_assert(!cuda::std::same_as<StrideIterator<NonSimpleCommonView>, ConstStrideIterator<NonSimpleCommonView>>);
static_assert(cuda::std::same_as<ConstStrideIterator<NonSimpleCommonView>::value_type, int>);
static_assert(cuda::std::same_as<ConstStrideIterator<NonSimpleCommonView>::difference_type, cuda::std::ptrdiff_t>);
static_assert(
  cuda::std::same_as<ConstStrideIterator<NonSimpleCommonView>::iterator_concept, cuda::std::random_access_iterator_tag>);
static_assert(cuda::std::same_as<ConstStrideIterator<NonSimpleCommonView>::iterator_category,
                                 cuda::std::random_access_iterator_tag>);
static_assert(cuda::std::random_access_iterator<StrideIterator<NonSimpleCommonView>>);
static_assert(cuda::std::random_access_iterator<ConstStrideIterator<NonSimpleCommonView>>);

// a single pass range that is its own sized sentinel stays an input iterator
static_assert(cuda::std::same_as<StrideIterator<SizedInputCommonView>::iterator_concept, cuda::std::input_iterator_tag>);
static_assert(!HasIteratorCategory<StrideIterator<SizedInputCommonView>>);

int main(int, char**)
{
  return 0;
}
