// Copyright 2025-2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#ifndef BOOST_MULTI_ADAPTORS_THRUST_REDUCE_BY_INDEX_HPP
#define BOOST_MULTI_ADAPTORS_THRUST_REDUCE_BY_INDEX_HPP
// #pragma once

#include <boost/multi/array.hpp>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <utility>

#ifdef __NVCC__
#define BOOST_MULTI_HD __host__ __device__
#else
#define BOOST_MULTI_HD
#endif

namespace boost::multi::thrust{
    
namespace detail {
template<class SizeType>
struct divide_by {
	SizeType divsr;
	BOOST_MULTI_HD constexpr auto operator()(SizeType divdn) const -> SizeType { return divdn/divsr; }
};

struct equal_index {  // thrust::equal_to is deprecated in CCCL 3.7
	template<class Index>
	BOOST_MULTI_HD constexpr auto operator()(Index const& a, Index const& b) const -> bool { return a == b; }
};

// tells (policy, M, sums) from (M, sums, op)
template<class Derived>
auto is_policy_aux(::thrust::execution_policy<Derived> const&) -> std::true_type;
auto is_policy_aux(...) -> std::false_type;

template<class T>
inline constexpr bool is_policy_v = decltype(detail::is_policy_aux(std::declval<std::decay_t<T> const&>()))::value;

// the system (CUDA, OpenMP, Metal, ...) of the memory where the result is written, used when there is no policy
template<class S>
using system_of_t = typename ::thrust::iterator_system<std::decay_t<decltype(std::declval<S&>().begin())>>::type;
}

template<class ExecutionPolicy, class T, class S, std::enable_if_t<detail::is_policy_v<ExecutionPolicy>, int> =0>
auto reduce_by_index(ExecutionPolicy&& ep, T const& M, S&& sums) -> S&& {
	assert(M.extent() == sums.extent());

	// auto const row_ids_begin =
	//     ::thrust::make_transform_iterator(
	// 		::thrust::make_counting_iterator(std::ptrdiff_t{0}),
	// 		detail::divide_by<decltype(M.elements().size())>{M.elements().size()/M.size()}
	//     )
	// ;
	// auto const row_ids_end = row_ids_begin + M.elements().size();

	auto row_index = [] BOOST_MULTI_HD (typename T::index i, typename T::index /*j*/) { return i; } ^ M.extents();

	auto const row_ids_begin = row_index.elements().begin();
	auto const row_ids_end   = row_index.elements().end();

	// auto const row_ids_begin =
	//     ::thrust::make_transform_iterator(
	// 		M.extensions().elements().begin(),
	//         [] __host__ __device__ (typename T::indices_type e) -> std::ptrdiff_t { using std::get; return get<0>(e); }
	//     )
	// ;
	// auto const row_ids_end = row_ids_begin + M.num_elements();

	::thrust::reduce_by_key(
        std::forward<ExecutionPolicy>(ep),
		row_ids_begin, row_ids_end,
		M.elements().begin(),
		::thrust::make_discard_iterator(),
		sums.begin()
	);

	return std::forward<S>(sums);
}

template<class ExecutionPolicy, class T, class S, class BinaryOp>
auto reduce_by_index(ExecutionPolicy&& ep, T const& M, S&& sums, BinaryOp&& op) -> S&& {
	assert(M.extent() == sums.extent());

	auto const row_ids_begin =
	    ::thrust::make_transform_iterator(
			::thrust::make_counting_iterator(std::ptrdiff_t{0}),
			detail::divide_by<decltype(M.num_elements())>{M.num_elements()/M.size()}
	    )
	;
	auto const row_ids_end = row_ids_begin + M.num_elements();

	// auto const row_ids_begin =
	//     thrust::make_transform_iterator(
	// 		M.extensions().elements().begin(),
	//         [] __host__ __device__ (typename T::indexes e) -> std::ptrdiff_t { using std::get; return get<0>(e); }
	//     )
	// ;
	// auto const row_ids_end = row_ids_begin + M.num_elements();

	::thrust::reduce_by_key(
        std::forward<ExecutionPolicy>(ep),
		row_ids_begin, row_ids_end,
		M.elements().begin(),
		::thrust::make_discard_iterator(),
		sums.begin(),
		detail::equal_index{},
		std::forward<BinaryOp>(op)
	);

	return std::forward<S>(sums);
}

template<class T, class S, std::enable_if_t<multi::has_extents<std::decay_t<S>>::value, int> =0>
auto reduce_by_index(T const& M, S&& sums) -> S&& {
    return reduce_by_index(detail::system_of_t<S>{}, M, std::forward<S>(sums));
}

template<class T, class S, class BinOp, std::enable_if_t<!detail::is_policy_v<T>, int> =0>
auto reduce_by_index(T const& M, S&& sums, BinOp&& op) -> S&& {
    return reduce_by_index(detail::system_of_t<S>{}, M, std::forward<S>(sums), std::forward<BinOp>(op));
}

template<class T>
auto reduce_by_index(T const& M) {
    multi::array<typename T::element, 1, typename T::allocator_type> ret(multi::extents_t<1>{M.extent()}, M.get_allocator());  // one per row
    return reduce_by_index(M, std::move(ret));
}

template<
	class T, class BinOp, class TE = typename T::element,
	std::enable_if_t<! multi::has_extents<std::decay_t<BinOp>>::value, int> =0,
	class = decltype(std::declval<BinOp>()(std::declval<TE>(), std::declval<TE>()))
>
auto reduce_by_index(T const& M, BinOp&& op) {
    multi::array<TE, 1, typename T::allocator_type> ret(multi::extents_t<1>{M.extent()}, M.get_allocator());  // one per row
    return reduce_by_index(M, std::move(ret), std::forward<BinOp>(op));
}

}

#undef BOOST_MULTI_HD

#endif  // BOOST_MULTI_ADAPTORS_THRUST_REDUCE_BY_INDEX_HPP_
