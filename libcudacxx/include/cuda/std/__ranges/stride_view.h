// -*- C++ -*-
//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//
#ifndef _CUDA_STD___RANGES_STRIDE_VIEW_H
#define _CUDA_STD___RANGES_STRIDE_VIEW_H

#include <cuda/std/detail/__config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__cmath/ceil_div.h>
#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  include <cuda/std/__compare/three_way_comparable.h>
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#include <cuda/std/__concepts/constructible.h>
#include <cuda/std/__concepts/convertible_to.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__concepts/equality_comparable.h>
#include <cuda/std/__functional/bind_back.h>
#include <cuda/std/__iterator/advance.h>
#include <cuda/std/__iterator/concepts.h>
#include <cuda/std/__iterator/default_sentinel.h>
#include <cuda/std/__iterator/distance.h>
#include <cuda/std/__iterator/iter_move.h>
#include <cuda/std/__iterator/iter_swap.h>
#include <cuda/std/__iterator/iterator_traits.h>
#include <cuda/std/__ranges/access.h>
#include <cuda/std/__ranges/all.h>
#include <cuda/std/__ranges/concepts.h>
#include <cuda/std/__ranges/enable_borrowed_range.h>
#include <cuda/std/__ranges/range_adaptor.h>
#include <cuda/std/__ranges/view_interface.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_nothrow_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_copy_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_default_constructible.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/make_unsigned.h>
#include <cuda/std/__type_traits/maybe_const.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>

#include <cuda/std/__cccl/prologue.h>

_CCCL_BEGIN_NAMESPACE_CUDA_STD_RANGES

// [range.stride.iterator] `iterator_category` is only present when `_Base` models `forward_range`
template <class _Base, class = void>
struct __stride_view_iterator_category_base
{};

template <class _Base>
struct __stride_view_iterator_category_base<_Base, enable_if_t<forward_range<_Base>>>
{
  using _Cat _CCCL_NODEBUG = typename iterator_traits<iterator_t<_Base>>::iterator_category;

  using iterator_category =
    conditional_t<derived_from<_Cat, random_access_iterator_tag>, random_access_iterator_tag, _Cat>;
};

_LIBCUDACXX_BEGIN_HIDDEN_FRIEND_NAMESPACE

#if _CCCL_HAS_CONCEPTS()
template <input_range _View>
  requires view<_View>
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
template <class _View, enable_if_t<input_range<_View>, int> = 0, enable_if_t<view<_View>, int> = 0>
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^
class stride_view : public view_interface<stride_view<_View>>
{
  _CCCL_NO_UNIQUE_ADDRESS _View __base_;
  range_difference_t<_View> __stride_;

public:
  template <bool _Const>
  class __iterator : public __stride_view_iterator_category_base<__maybe_const<_Const, _View>>
  {
    using _Parent _CCCL_NODEBUG = __maybe_const<_Const, stride_view>;
    using _Base _CCCL_NODEBUG   = __maybe_const<_Const, _View>;

    iterator_t<_Base> __current_                     = iterator_t<_Base>();
    _CCCL_NO_UNIQUE_ADDRESS sentinel_t<_Base> __end_ = sentinel_t<_Base>();
    range_difference_t<_Base> __stride_              = 0;

    // How many steps the last advance came up short because it ran into the end of the base range,
    // so that stepping backwards or measuring a distance can put __current_ back on the stride grid.
    range_difference_t<_Base> __missing_ = 0;

    template <bool>
    friend class __iterator;

    friend class stride_view;

    _CCCL_API constexpr __iterator(
      _Parent& __parent, iterator_t<_Base> __current, range_difference_t<_Base> __missing = 0)
        : __current_(::cuda::std::move(__current))
        , __end_(::cuda::std::ranges::end(__parent.__base_))
        , __stride_(__parent.__stride_)
        , __missing_(__missing)
    {}

  public:
    using difference_type = range_difference_t<_Base>;
    using value_type      = range_value_t<_Base>;
    using iterator_concept =
      conditional_t<random_access_range<_Base>,
                    random_access_iterator_tag,
                    conditional_t<bidirectional_range<_Base>,
                                  bidirectional_iterator_tag,
                                  conditional_t<forward_range<_Base>, forward_iterator_tag, input_iterator_tag>>>;

#if _CCCL_HAS_CONCEPTS()
    _CCCL_HIDE_FROM_ABI __iterator()
      requires default_initializable<iterator_t<_Base>>
    = default;
#else // ^^^ _CCCL_HAS_CONCEPTS() ^^^ / vvv !_CCCL_HAS_CONCEPTS() vvv
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(default_initializable<iterator_t<_Base2>>)
    _CCCL_API constexpr __iterator() noexcept(is_nothrow_default_constructible_v<iterator_t<_Base2>>
                                              && is_nothrow_default_constructible_v<sentinel_t<_Base2>>)
    {}
#endif // ^^^ !_CCCL_HAS_CONCEPTS() ^^^

    // Note: `__other` should always be `__iterator<false>`, but directly using
    // `__iterator<false>` is ill-formed when `_Const` is false
    // (see http://wg21.link/class.copy.ctor#5).
    _CCCL_TEMPLATE(bool _OtherConst = _Const)
    _CCCL_REQUIRES(_OtherConst _CCCL_AND convertible_to<iterator_t<_View>, iterator_t<_Base>> _CCCL_AND
                     convertible_to<sentinel_t<_View>, sentinel_t<_Base>>)
    _CCCL_API constexpr __iterator(__iterator<!_OtherConst> __other)
        : __current_(::cuda::std::move(__other.__current_))
        , __end_(::cuda::std::move(__other.__end_))
        , __stride_(__other.__stride_)
        , __missing_(__other.__missing_)
    {}

    [[nodiscard]] _CCCL_API constexpr iterator_t<_Base>
    base() && noexcept(is_nothrow_move_constructible_v<iterator_t<_Base>>)
    {
      return ::cuda::std::move(__current_);
    }

    [[nodiscard]] _CCCL_API constexpr const iterator_t<_Base>& base() const& noexcept
    {
      return __current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API constexpr decltype(auto) operator*() const
    {
      _CCCL_ASSERT(__current_ != __end_, "cuda::std::ranges::stride_view::__iterator: dereferencing the end iterator");
      return *__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_API constexpr __iterator& operator++()
    {
      _CCCL_ASSERT(__current_ != __end_, "cuda::std::ranges::stride_view::__iterator: incrementing past the end");
      __missing_ = ::cuda::std::ranges::advance(__current_, __stride_, __end_);
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES((!forward_range<_Base2>) )
    _CCCL_API constexpr void operator++(int)
    {
      ++*this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(forward_range<_Base2>)
    _CCCL_API constexpr __iterator operator++(int)
    {
      auto __tmp = *this;
      ++*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator& operator--()
    {
      ::cuda::std::ranges::advance(__current_, __missing_ - __stride_);
      __missing_ = 0;
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(bidirectional_range<_Base2>)
    _CCCL_API constexpr __iterator operator--(int)
    {
      auto __tmp = *this;
      --*this;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator+=(difference_type __n)
    {
      if (__n > 0)
      {
        // only check the precondition when the distance to the end is available in constant time
        if constexpr (sized_sentinel_for<sentinel_t<_Base>, iterator_t<_Base>>)
        {
          _CCCL_ASSERT(__end_ - __current_ > __stride_ * (__n - 1),
                       "cuda::std::ranges::stride_view::__iterator: advancing past the end");
        }
        // only the final step can run into the end, so take it separately to record __missing_
        ::cuda::std::ranges::advance(__current_, __stride_ * (__n - 1));
        __missing_ = ::cuda::std::ranges::advance(__current_, __stride_, __end_);
      }
      else if (__n < 0)
      {
        ::cuda::std::ranges::advance(__current_, __stride_ * __n + __missing_);
        __missing_ = 0;
      }
      return *this;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    _CCCL_API constexpr __iterator& operator-=(difference_type __n)
    {
      return *this += -__n;
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2>)
    [[nodiscard]] _CCCL_API constexpr decltype(auto) operator[](difference_type __n) const
    {
      return *(*this + __n);
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(const __iterator& __x, default_sentinel_t)
    {
      return __x.__current_ == __x.__end_;
    }
#if _CCCL_STD_VER <= 2017
    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr bool operator==(default_sentinel_t, const __iterator& __x)
    {
      return __x.__current_ == __x.__end_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(const __iterator& __x, default_sentinel_t)
    {
      return !(__x.__current_ == __x.__end_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr bool operator!=(default_sentinel_t, const __iterator& __x)
    {
      return !(__x.__current_ == __x.__end_);
    }
#endif // _CCCL_STD_VER <= 2017

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator==(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(equality_comparable<iterator_t<_Base2>>)
    {
      return __x.__current_ == __y.__current_;
    }
#if _CCCL_STD_VER <= 2017
    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator!=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(equality_comparable<iterator_t<_Base2>>)
    {
      return !(__x.__current_ == __y.__current_);
    }
#endif // _CCCL_STD_VER <= 2017

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator<(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __x.__current_ < __y.__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator>(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return __y.__current_ < __x.__current_;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return !(__y.__current_ < __x.__current_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator>=(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(bool)(random_access_range<_Base2>)
    {
      return !(__x.__current_ < __y.__current_);
    }

#if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(random_access_range<_Base2> _CCCL_AND three_way_comparable<iterator_t<_Base2>>)
    [[nodiscard]] _CCCL_API friend constexpr auto operator<=>(const __iterator& __x, const __iterator& __y)
    {
      return __x.__current_ <=> __y.__current_;
    }
#endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(const __iterator& __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      auto __tmp = __i;
      __tmp += __n;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator+(difference_type __n, const __iterator& __i)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      auto __tmp = __i;
      __tmp += __n;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator& __i, difference_type __n)
      _CCCL_TRAILING_REQUIRES(__iterator)(random_access_range<_Base2>)
    {
      auto __tmp = __i;
      __tmp -= __n;
      return __tmp;
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator& __x, const __iterator& __y)
      _CCCL_TRAILING_REQUIRES(difference_type)(sized_sentinel_for<iterator_t<_Base2>, iterator_t<_Base2>>)
    {
      const difference_type __n = __x.__current_ - __y.__current_;
      if constexpr (forward_range<_Base2>)
      {
        // __missing_ puts both operands back on a multiple of the stride, so the division is exact
        return static_cast<difference_type>((__n + __x.__missing_ - __y.__missing_) / __x.__stride_);
      }
      else
      {
        // `::cuda::ceil_div` requires a non negative dividend, so the sign is handled separately
        return static_cast<difference_type>(
          __n < 0 ? -::cuda::ceil_div(-__n, __x.__stride_) : ::cuda::ceil_div(__n, __x.__stride_));
      }
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(default_sentinel_t, const __iterator& __x)
      _CCCL_TRAILING_REQUIRES(difference_type)(sized_sentinel_for<sentinel_t<_Base2>, iterator_t<_Base2>>)
    {
      return static_cast<difference_type>(::cuda::ceil_div(__x.__end_ - __x.__current_, __x.__stride_));
    }

    _CCCL_EXEC_CHECK_DISABLE
    template <class _Base2 = _Base>
    [[nodiscard]] _CCCL_API friend constexpr auto operator-(const __iterator& __x, default_sentinel_t)
      _CCCL_TRAILING_REQUIRES(difference_type)(sized_sentinel_for<sentinel_t<_Base2>, iterator_t<_Base2>>)
    {
      return static_cast<difference_type>(-::cuda::ceil_div(__x.__end_ - __x.__current_, __x.__stride_));
    }

    _CCCL_EXEC_CHECK_DISABLE
    [[nodiscard]] _CCCL_API friend constexpr range_rvalue_reference_t<_Base>
    iter_move(const __iterator& __i) noexcept(noexcept(::cuda::std::ranges::iter_move(__i.__current_)))
    {
      return ::cuda::std::ranges::iter_move(__i.__current_);
    }

    _CCCL_EXEC_CHECK_DISABLE
    _CCCL_TEMPLATE(class _Base2 = _Base)
    _CCCL_REQUIRES(indirectly_swappable<iterator_t<_Base2>>)
    _CCCL_API friend constexpr void
    iter_swap(const __iterator& __x, const __iterator& __y) noexcept(__noexcept_swappable<iterator_t<_Base2>>)
    {
      ::cuda::std::ranges::iter_swap(__x.__current_, __y.__current_);
    }
  };

  _CCCL_API constexpr explicit stride_view(_View __base, range_difference_t<_View> __stride)
      : __base_(::cuda::std::move(__base))
      , __stride_(__stride)
  {
    _CCCL_ASSERT(__stride > 0, "cuda::std::ranges::stride_view: stride must be positive");
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(copy_constructible<_View2>)
  [[nodiscard]] _CCCL_API constexpr _View base() const& noexcept(is_nothrow_copy_constructible_v<_View>)
  {
    return __base_;
  }

  [[nodiscard]] _CCCL_API constexpr _View base() && noexcept(is_nothrow_move_constructible_v<_View>)
  {
    return ::cuda::std::move(__base_);
  }

  [[nodiscard]] _CCCL_API constexpr range_difference_t<_View> stride() const noexcept
  {
    return __stride_;
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr __iterator<false> begin()
  {
    return __iterator<false>{*this, ::cuda::std::ranges::begin(__base_)};
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr __iterator<true> begin() const
  {
    return __iterator<true>{*this, ::cuda::std::ranges::begin(__base_)};
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES((!__simple_view<_View2>) )
  [[nodiscard]] _CCCL_API constexpr auto end()
  {
    if constexpr (common_range<_View> && sized_range<_View> && forward_range<_View>)
    {
      // the subexpressions integer-promote, so cast back to avoid narrowing on small difference types
      const auto __missing = static_cast<range_difference_t<_View>>(
        (__stride_ - ::cuda::std::ranges::distance(__base_) % __stride_) % __stride_);
      return __iterator<false>{*this, ::cuda::std::ranges::end(__base_), __missing};
    }
    else if constexpr (common_range<_View> && !bidirectional_range<_View>)
    {
      return __iterator<false>{*this, ::cuda::std::ranges::end(__base_)};
    }
    else
    {
      return default_sentinel;
    }
    _CCCL_UNREACHABLE();
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto end() const
  {
    if constexpr (common_range<const _View> && sized_range<const _View> && forward_range<const _View>)
    {
      // the subexpressions integer-promote, so cast back to avoid narrowing on small difference types
      const auto __missing = static_cast<range_difference_t<const _View>>(
        (__stride_ - ::cuda::std::ranges::distance(__base_) % __stride_) % __stride_);
      return __iterator<true>{*this, ::cuda::std::ranges::end(__base_), __missing};
    }
    else if constexpr (common_range<const _View> && !bidirectional_range<const _View>)
    {
      return __iterator<true>{*this, ::cuda::std::ranges::end(__base_)};
    }
    else
    {
      return default_sentinel;
    }
    _CCCL_UNREACHABLE();
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<_View2>)
  [[nodiscard]] _CCCL_API constexpr auto size()
  {
    return ::cuda::std::__to_unsigned_like(::cuda::ceil_div(::cuda::std::ranges::distance(__base_), __stride_));
  }

  _CCCL_TEMPLATE(class _View2 = _View)
  _CCCL_REQUIRES(sized_range<const _View2>)
  [[nodiscard]] _CCCL_API constexpr auto size() const
  {
    return ::cuda::std::__to_unsigned_like(::cuda::ceil_div(::cuda::std::ranges::distance(__base_), __stride_));
  }
};

template <class _Range>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES stride_view(_Range&&, range_difference_t<_Range>)
  -> stride_view<::cuda::std::ranges::views::all_t<_Range>>;

_LIBCUDACXX_END_HIDDEN_FRIEND_NAMESPACE(stride_view)

template <class _Tp>
inline constexpr bool enable_borrowed_range<stride_view<_Tp>> = enable_borrowed_range<_Tp>;

_CCCL_END_NAMESPACE_CUDA_STD_RANGES

_CCCL_BEGIN_NAMESPACE_CUDA_STD_VIEWS
_CCCL_BEGIN_NAMESPACE_CPO(__stride)

struct __fn
{
  _CCCL_TEMPLATE(class _Range, class _Np)
  _CCCL_REQUIRES(
    viewable_range<_Range> _CCCL_AND input_range<_Range> _CCCL_AND convertible_to<_Np, range_difference_t<_Range>>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Range&& __range, _Np&& __n) noexcept(noexcept(stride_view<all_t<_Range>>{
    ::cuda::std::forward<_Range>(__range), static_cast<range_difference_t<_Range>>(::cuda::std::forward<_Np>(__n))}))
    -> stride_view<all_t<_Range>>
  {
    return stride_view<all_t<_Range>>{
      ::cuda::std::forward<_Range>(__range), static_cast<range_difference_t<_Range>>(::cuda::std::forward<_Np>(__n))};
  }

  _CCCL_TEMPLATE(class _Np)
  _CCCL_REQUIRES(constructible_from<decay_t<_Np>, _Np>)
  [[nodiscard]] _CCCL_API constexpr auto
  _CCCL_STATIC_CALL_OPERATOR(_Np&& __n) noexcept(is_nothrow_constructible_v<decay_t<_Np>, _Np>)
  {
    return __pipeable(::cuda::std::__bind_back(__fn{}, ::cuda::std::forward<_Np>(__n)));
  }
};

_CCCL_END_NAMESPACE_CPO

inline namespace __cpo
{
_CCCL_GLOBAL_CONSTANT auto stride = __stride::__fn{};
} // namespace __cpo

_CCCL_END_NAMESPACE_CUDA_STD_VIEWS

#include <cuda/std/__cccl/epilogue.h>

#endif // _CUDA_STD___RANGES_STRIDE_VIEW_H
