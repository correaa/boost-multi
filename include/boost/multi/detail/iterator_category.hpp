// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#ifndef BOOST_MULTI_DETAIL_ITERATOR_CATEGORY_HPP
#define BOOST_MULTI_DETAIL_ITERATOR_CATEGORY_HPP
// #pragma once

#include <iterator>     // for iterator_traits, random_access_iterator_tag, contiguous_iterator_tag
#include <type_traits>  // for conditional_t, is_base_of_v, is_same_v, void_t

namespace boost::multi::detail {

template<class Category>
constexpr bool is_contiguous_category_v =
#if (__cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L)) && (!defined(__clang__) || __clang_major__ != 10)  // same condition as stride_traits
	std::is_base_of_v<std::contiguous_iterator_tag, Category>;
#else
	false;
#endif

template<class Ptr, class Default, class = void>
struct pointer_category_or_impl {
	using type = Default;
};

template<class Ptr, class Default>
struct pointer_category_or_impl<Ptr, Default, std::void_t<typename std::iterator_traits<Ptr>::iterator_category>> {
	using ptr_category = typename std::iterator_traits<Ptr>::iterator_category;
	using type         = std::conditional_t<
				std::is_same_v<Default, std::random_access_iterator_tag> && std::is_base_of_v<std::random_access_iterator_tag, ptr_category> && !is_contiguous_category_v<ptr_category>,
				ptr_category, Default>;
};

// Iterator category of a multi iterator over elements pointed to by Ptr.
// When multi would say plain random access and the pointer's own category refines it (e.g. a library's tagged category,
// which carries the pointer's execution system, as Thrust's pointers do), the pointer's category is used.
// This way Thrust finds the system of the pointer through `std::iterator_traits`, with no Thrust code in multi.
// Contiguous pointer categories are not forwarded (a multi iterator over them is strided).
// Pointers without iterator traits keep Default.
template<class Ptr, class Default>
using pointer_category_or = typename pointer_category_or_impl<Ptr, Default>::type;

}  // end namespace boost::multi::detail

#endif  // BOOST_MULTI_DETAIL_ITERATOR_CATEGORY_HPP
