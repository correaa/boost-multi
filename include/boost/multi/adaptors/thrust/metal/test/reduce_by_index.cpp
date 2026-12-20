// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// Reductions of the rows of arrays in Metal memory, all the forms of reduce_by_index.
// They are computed on the host for now, https://gitlab.com/correaa/thrust-metal/-/work_items/1

#include <boost/multi/adaptors/thrust/reduce_by_index.hpp>
#include <boost/multi/array.hpp>

#include <boost/core/lightweight_test.hpp>

#include <thrust/system/metal/execution_policy.h>
#include <thrust/system/metal/memory.h>

#include <functional>   // for std::plus, std::multiplies
#include <type_traits>  // for std::is_same_v

namespace multi = boost::multi;

template<class T, multi::dimensionality_type D>
using metal_array = multi::array<T, D, thrust::metal::allocator<T>>;

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	// not square, so rows and columns cannot be confused
	metal_array<int, 2> const arr = {
		{1, 2, 3, 4},
		{5, 6, 7, 8},
		{9, 1, 2, 3},
	};

	metal_array<int, 1> const sums     = {10, 26, 15};
	metal_array<int, 1> const products = {24, 1680, 54};

	// result given
	{
		metal_array<int, 1> res({3}, 0);
		multi::thrust::reduce_by_index(arr, res);
		BOOST_TEST( res == sums );
	}
	{
		metal_array<int, 1> res({3}, 0);
		multi::thrust::reduce_by_index(arr, res, std::multiplies<int>{});
		BOOST_TEST( res == products );
	}

	// result given, with policy
	{
		metal_array<int, 1> res({3}, 0);
		multi::thrust::reduce_by_index(thrust::metal::par, arr, res);
		BOOST_TEST( res == sums );
	}
	{
		metal_array<int, 1> res({3}, 0);
		multi::thrust::reduce_by_index(thrust::metal::par, arr, res, std::multiplies<int>{});
		BOOST_TEST( res == products );
	}

	// result returned
	{
		auto const res = multi::thrust::reduce_by_index(arr);
		static_assert(std::is_same_v<decltype(res), metal_array<int, 1> const>);
		BOOST_TEST( res.size() == 3 );
		BOOST_TEST( res == sums );
	}
	{
		auto const res = multi::thrust::reduce_by_index(arr, std::multiplies<int>{});
		static_assert(std::is_same_v<decltype(res), metal_array<int, 1> const>);
		BOOST_TEST( res.size() == 3 );
		BOOST_TEST( res == products );
	}

	// reduction of the columns, into part of an array
	{
		metal_array<int, 2> res({2, 4}, 0);
		multi::thrust::reduce_by_index(arr.rotated(), res[1]);
		BOOST_TEST( res[1][0] == 15 );
		BOOST_TEST( res[1][3] == 15 );
		BOOST_TEST( res[0][0] ==  0 );
	}

	// three dimensions, all the elements under each leading index
	{
		metal_array<int, 3> const cube({2, 3, 4}, 1);

		auto const res = multi::thrust::reduce_by_index(cube, std::plus<int>{});
		BOOST_TEST( res.size() == 2 );
		BOOST_TEST( res[0] == 12 );
		BOOST_TEST( res[1] == 12 );
	}

	// the matrix can be a function of the indices
	{
		metal_array<int, 1> res({3}, 0);
		multi::thrust::reduce_by_index([](multi::index ix, multi::index iy) { return static_cast<int>(ix * iy); } ^ multi::extents_t<2>(3, 4), res);
		BOOST_TEST( res[0] ==  0 );
		BOOST_TEST( res[2] == 12 );
	}

	return boost::report_errors();
}
