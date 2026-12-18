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

// [iterator.range]: the range access function templates are available when <optional> is included (LWG4131)

#include <cuda/std/cassert>
#include <cuda/std/optional>

#include "test_macros.h"

TEST_FUNC constexpr void test_array()
{
  int arr[3] = {1, 2, 3};
  assert(cuda::std::begin(arr) == arr);
  assert(cuda::std::end(arr) == arr + 3);
  assert(cuda::std::cbegin(arr) == arr);
  assert(cuda::std::cend(arr) == arr + 3);
  assert(*cuda::std::rbegin(arr) == 3);
  assert(cuda::std::rend(arr).base() == arr);
  assert(*cuda::std::crbegin(arr) == 3);
  assert(cuda::std::crend(arr).base() == arr);
  assert(cuda::std::size(arr) == 3);
  assert(cuda::std::ssize(arr) == 3);
  assert(!cuda::std::empty(arr));
  assert(cuda::std::data(arr) == arr);
}

TEST_FUNC constexpr void test_optional()
{
  cuda::std::optional<int> opt{42};
  const cuda::std::optional<int>& copt = opt;
  assert(cuda::std::begin(opt) == opt.begin());
  assert(cuda::std::end(opt) == opt.end());
  assert(cuda::std::cbegin(opt) == copt.begin());
  assert(cuda::std::cend(opt) == copt.end());
}

TEST_FUNC constexpr bool test()
{
  test_array();
  test_optional();

  return true;
}

int main(int, char**)
{
  test();
#ifdef _CCCL_BUILTIN_ADDRESSOF
  static_assert(test());
#endif // _CCCL_BUILTIN_ADDRESSOF

  return 0;
}
