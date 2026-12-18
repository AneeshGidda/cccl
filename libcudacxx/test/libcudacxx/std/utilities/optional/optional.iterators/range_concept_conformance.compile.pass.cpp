//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// <cuda/std/optional>

// template<class T>
//   constexpr bool ranges::enable_view<optional<T>> = true;
// template<class T>
//   constexpr bool ranges::enable_borrowed_range<optional<T&>> = true;

#include <cuda/std/concepts>
#include <cuda/std/optional>
#include <cuda/std/ranges>
#include <cuda/std/type_traits>

#include "test_macros.h"

template <class T, class = void>
inline constexpr bool has_iterator = false;

template <class T>
inline constexpr bool has_iterator<T, cuda::std::void_t<typename T::iterator>> = true;

template <class T, class = void>
inline constexpr bool has_const_iterator = false;

template <class T>
inline constexpr bool has_const_iterator<T, cuda::std::void_t<typename T::const_iterator>> = true;

template <class T>
TEST_FUNC constexpr void test()
{
  using Opt = cuda::std::optional<T>;

  static_assert(cuda::std::same_as<cuda::std::ranges::iterator_t<Opt>, typename Opt::iterator>);
  static_assert(cuda::std::ranges::common_range<Opt>);
  static_assert(cuda::std::ranges::contiguous_range<Opt>);
  static_assert(cuda::std::ranges::sized_range<Opt>);
  static_assert(cuda::std::ranges::enable_view<Opt>);
  static_assert(cuda::std::ranges::view<Opt> == (cuda::std::is_reference_v<T> || cuda::std::movable<T>) );
  static_assert(cuda::std::ranges::borrowed_range<Opt> == cuda::std::is_reference_v<T>);
  static_assert(cuda::std::ranges::enable_borrowed_range<Opt> == cuda::std::is_reference_v<T>);

  static_assert(cuda::std::ranges::contiguous_range<const Opt>);
  static_assert(!cuda::std::ranges::enable_view<const Opt>);
  static_assert(!cuda::std::ranges::view<const Opt>);

  if constexpr (cuda::std::is_reference_v<T>)
  {
    static_assert(!has_const_iterator<Opt>);
    static_assert(cuda::std::same_as<cuda::std::ranges::iterator_t<const Opt>, typename Opt::iterator>);
  }
  else
  {
    static_assert(cuda::std::same_as<cuda::std::ranges::iterator_t<const Opt>, typename Opt::const_iterator>);
  }
}

// optional<T&> only has an iterator if T is an object type other than an array of unknown bound (LWG4308)
TEST_FUNC constexpr void test_ref_iterator_constraint()
{
  using FunctionRef = cuda::std::optional<int (&)()>;
  static_assert(!has_iterator<FunctionRef>);
  static_assert(!cuda::std::ranges::range<FunctionRef>);

  using UnboundedArrayRef = cuda::std::optional<int (&)[]>;
  static_assert(!has_iterator<UnboundedArrayRef>);
  static_assert(!cuda::std::ranges::range<UnboundedArrayRef>);

  using BoundedArrayRef = cuda::std::optional<int (&)[3]>;
  static_assert(has_iterator<BoundedArrayRef>);
  static_assert(cuda::std::same_as<cuda::std::ranges::iterator_t<BoundedArrayRef>, typename BoundedArrayRef::iterator>);
  static_assert(cuda::std::ranges::contiguous_range<BoundedArrayRef>);
  static_assert(cuda::std::ranges::borrowed_range<BoundedArrayRef>);
}

TEST_FUNC constexpr bool test()
{
  test<int>();
  test<const int>();
  test<int&>();
  test<const int&>();
  test_ref_iterator_constraint();

  return true;
}

static_assert(test());

int main(int, char**)
{
  return 0;
}
