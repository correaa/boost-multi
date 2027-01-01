// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#include <boost/multi/adaptors/thrust.hpp>
#include <boost/multi/array.hpp>

#include <boost/core/lightweight_test.hpp>

namespace multi = boost::multi;

auto main() -> int {
	multi::array<double, 2> h({4, 3});
	for(int i = 0; i != 12; ++i) { h.data_elements()[i] = i; }  // the column 1 is 1 4 7 10

	multi::array<double, 2, thrust::cuda::allocator<double>> d({4, 3});
	d = h;

	multi::array<double, 2> const back = d;
	BOOST_TEST( back == h );

	return boost::report_errors();
}
