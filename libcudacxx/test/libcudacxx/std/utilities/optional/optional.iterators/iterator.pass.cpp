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

// constexpr iterator optional<T>::begin() noexcept;
// constexpr const_iterator optional<T>::begin() const noexcept;
// constexpr iterator optional<T>::end() noexcept;
// constexpr const_iterator optional<T>::end() const noexcept;
// constexpr auto optional<T&>::begin() const noexcept;
// constexpr auto optional<T&>::end() const noexcept;

#include <cuda/std/cassert>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/optional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "operator_hijacker.h"
#include "test_macros.h"

template <class T>
TEST_FUNC constexpr void test()
{
  using Opt      = cuda::std::optional<T>;
  using Value    = cuda::std::remove_reference_t<T>;
  using Iter     = typename Opt::iterator;
  using ConstRef = cuda::std::conditional_t<cuda::std::is_reference_v<T>, Value&, const Value&>;

  static_assert(cuda::std::contiguous_iterator<Iter>);
  static_assert(cuda::std::is_same_v<cuda::std::iter_value_t<Iter>, cuda::std::remove_cv_t<Value>>);
  static_assert(cuda::std::is_same_v<cuda::std::iter_reference_t<Iter>, Value&>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Opt&>().begin()), Iter>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<Opt&>().end()), Iter>);
  static_assert(
    cuda::std::is_same_v<cuda::std::iter_reference_t<decltype(cuda::std::declval<const Opt&>().begin())>, ConstRef>);
  static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Opt&>().begin()),
                                     decltype(cuda::std::declval<const Opt&>().end())>);
  if constexpr (!cuda::std::is_reference_v<T>)
  {
    using CIter = typename Opt::const_iterator;
    static_assert(cuda::std::contiguous_iterator<CIter>);
    static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const Opt&>().begin()), CIter>);
    static_assert(cuda::std::is_convertible_v<Iter, CIter>);
    static_assert(!cuda::std::is_convertible_v<Iter, Value*>);
  }

  {
    Opt opt;
    static_assert(noexcept(opt.begin()));
    static_assert(noexcept(opt.end()));
    static_assert(noexcept(cuda::std::as_const(opt).begin()));
    static_assert(noexcept(cuda::std::as_const(opt).end()));

    assert(opt.begin() == opt.end());
    assert(opt.end() - opt.begin() == 0);
    assert(cuda::std::as_const(opt).begin() == cuda::std::as_const(opt).end());
  }

  {
    Value value{};
    Opt opt{value};
    assert(opt.begin() != opt.end());
    assert(opt.begin() < opt.end());
    assert(opt.begin() + 1 == opt.end());
    assert(opt.end() - opt.begin() == 1);
    assert(cuda::std::as_const(opt).end() - opt.begin() == 1);
    assert(cuda::std::addressof(*opt.begin()) == cuda::std::addressof(*opt));
    assert(cuda::std::addressof(*cuda::std::as_const(opt).begin()) == cuda::std::addressof(*opt));
    assert(cuda::std::to_address(opt.begin()) == cuda::std::addressof(*opt));
    if constexpr (cuda::std::is_reference_v<T>)
    {
      assert(cuda::std::addressof(*opt.begin()) == cuda::std::addressof(value));
    }
  }
}

// Disengaging and reengaging optional<T> is only constexpr since C++20
template <class T>
TEST_FUNC constexpr void test_reengage()
{
  cuda::std::remove_reference_t<T> value{};
  cuda::std::optional<T> opt{value};
  opt.reset();
  assert(opt.begin() == opt.end());
  opt.emplace(value);
  assert(opt.begin() + 1 == opt.end());
}

TEST_FUNC constexpr void test_iteration()
{
  cuda::std::optional<int> opt{1};
  for (int& elem : opt)
  {
    elem = 42;
  }
  assert(*opt == 42);

  int value = 1;
  const cuda::std::optional<int&> ref{value};
  for (int& elem : ref)
  {
    elem = 42;
  }
  assert(value == 42);

  int count = 0;
  for (int elem : cuda::std::optional<int>{})
  {
    count += elem;
  }
  assert(count == 0);
}

TEST_FUNC constexpr bool test()
{
  test<int>();
  test<const int>();
  test<int&>();
  test<const int&>();
  test<operator_hijacker>();
  test<const operator_hijacker>();
  test<operator_hijacker&>();
  test<const operator_hijacker&>();
  test_iteration();

  return true;
}

TEST_FUNC constexpr bool test_reengage()
{
  test_reengage<int>();
  test_reengage<const int>();
  test_reengage<int&>();
  test_reengage<const int&>();

  return true;
}

int main(int, char**)
{
  test();
  test_reengage();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF
#if TEST_STD_VER >= 2020 && defined(_CCCL_BUILTIN_ADDRESSOF)
  static_assert(test_reengage());
#endif // TEST_STD_VER >= 2020 && _CCCL_BUILTIN_ADDRESSOF

  return 0;
}
