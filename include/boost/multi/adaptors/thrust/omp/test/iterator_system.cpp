// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// Thrust finds the execution system of multi's iterators from the element pointer's iterator category,
// without any multi Thrust adaptor (no `iterator_system` specializations), https://gitlab.com/correaa/boost-multi/-/issues/177

#include <boost/multi/array_ref.hpp>  // no multi Thrust adaptor on purpose

#include <boost/core/lightweight_test.hpp>

#include <thrust/execution_policy.h>         // for thrust::execution_policy
#include <thrust/iterator/iterator_traits.h>  // for thrust::iterator_system
#include <thrust/memory.h>                    // for thrust::pointer

#include <iterator>     // for std::iterator_traits, std::random_access_iterator_tag
#include <type_traits>  // for std::is_same_v, std::is_base_of_v
#include <utility>      // for std::declval

namespace {

// a Thrust system that is neither CUDA nor OpenMP (e.g. a distributed one), with its own tagged fancy pointer
struct my_system : thrust::execution_policy<my_system> {};

template<class T>
using my_pointer = thrust::pointer<T, my_system>;

template<class It>
using system_t = typename thrust::iterator_system<It>::type;

}  // end unnamed namespace

namespace multi = boost::multi;

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	static_assert(std::is_same_v<system_t<my_pointer<double>>, my_system>);  // sanity check of the test itself

	using A2D = multi::array_ref<double, 2, my_pointer<double>>;

	// rows, iterator in the leading dimension
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D&>().begin())>, my_system>);
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D const&>().begin())>, my_system>);

	// columns, iterator in the second dimension
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D&>().rotated().begin())>, my_system>);

	// elements of a row (1D, strided at compile time as far as the type is concerned)
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D&>()[0].begin())>, my_system>);

	// elements of a column
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D&>().rotated()[0].begin())>, my_system>);

	// all elements, flat
	static_assert(std::is_same_v<system_t<decltype(std::declval<A2D&>().elements().begin())>, my_system>);

	// the categories still refine random access, as the standard and multi require
	static_assert(std::is_base_of_v<std::random_access_iterator_tag, std::iterator_traits<decltype(std::declval<A2D&>().begin())>::iterator_category>);
	static_assert(std::is_base_of_v<std::random_access_iterator_tag, std::iterator_traits<decltype(std::declval<A2D&>().elements().begin())>::iterator_category>);

	// raw pointers are unaffected
	static_assert(std::is_same_v<std::iterator_traits<decltype(std::declval<multi::array_ref<double, 2>&>().begin())>::iterator_category, std::random_access_iterator_tag>);
	static_assert(std::is_same_v<std::iterator_traits<decltype(std::declval<multi::array_ref<double, 2>&>().elements().begin())>::iterator_category, std::random_access_iterator_tag>);

	return boost::report_errors();
}
