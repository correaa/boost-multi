// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// Multi arrays in Metal memory, there is no Metal-specific adaptor header

#include <boost/multi/array.hpp>

#include <boost/core/lightweight_test.hpp>

#include <thrust/system/metal/execution_policy.h>
#include <thrust/system/metal/memory.h>

#include <thrust/fill.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/transform.h>

#include <functional>   // for std::plus
#include <type_traits>  // for std::is_same_v

namespace multi = boost::multi;

template<class T, multi::dimensionality_type D>
using metal_array = multi::array<T, D, thrust::metal::allocator<T>>;

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	// Thrust finds the Metal system from the iterators
	static_assert(std::is_same_v<thrust::iterator_system<metal_array<float, 2>::iterator>::type, thrust::metal::tag>);
	static_assert(std::is_same_v<thrust::iterator_system<metal_array<float, 1>::iterator>::type, thrust::metal::tag>);

	// allocation and element access from the host
	{
		metal_array<float, 2> arr({3, 4}, 1.0F);

		BOOST_TEST( thrust::metal::buffer_of(arr.data_elements()).buffer != nullptr );

		arr[1][2] = 42.0F;

		BOOST_TEST( arr[1][2] == 42.0F );
		BOOST_TEST( arr[2][3] ==  1.0F );
	}

	// copies, to and from host arrays
	{
		multi::array<float, 2> const host = {
			{1.0F, 2.0F, 3.0F},
			{4.0F, 5.0F, 6.0F},
		};

		metal_array<float, 2> arr(host.extents());
		arr() = host();
		BOOST_TEST( arr[1][0] == 4.0F );

		metal_array<float, 2> const copy = arr;
		BOOST_TEST( copy == arr );
		BOOST_TEST( copy.data_elements() != arr.data_elements() );

		multi::array<float, 2> back(arr.extents());
		back() = arr();
		BOOST_TEST( back == host );
	}

	// contiguous elements: the algorithms run as kernels
	{
		auto const old_threshold = thrust::metal::dispatch_threshold(0);  // use the GPU for any size

		metal_array<float, 2> arr({10, 20});
		metal_array<float, 2> res({10, 20});

		auto const before = thrust::metal::dispatches();

		thrust::fill_n(arr.data_elements(), arr.num_elements(), 3.0F);
		thrust::transform(thrust::metal::par, arr.data_elements(), arr.data_elements() + arr.num_elements(), arr.data_elements(), res.data_elements(), std::plus<float>{});

		BOOST_TEST( thrust::metal::dispatches() == before + 2 );
		BOOST_TEST( arr[9][19] == 3.0F );
		BOOST_TEST( res[0][ 0] == 6.0F );
		BOOST_TEST( res[9][19] == 6.0F );

		thrust::metal::dispatch_threshold(old_threshold);
	}

	// strided elements: the same calls work, on the host
	{
		metal_array<float, 2> arr({10, 20}, 1.0F);

		auto&& col = arr.rotated()[5];
		thrust::fill(col.begin(), col.end(), 7.0F);

		BOOST_TEST( arr[0][5] == 7.0F );
		BOOST_TEST( arr[9][5] == 7.0F );
		BOOST_TEST( arr[9][4] == 1.0F );
		BOOST_TEST( arr[9][6] == 1.0F );
	}

	return boost::report_errors();
}
