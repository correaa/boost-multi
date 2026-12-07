// Copyright 2023-2026 Alfredo A. Correa
// Copyright 2024 Matt Borland
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#include <boost/multi/array.hpp>  // for array, layout_t, static_array

#include <boost/core/lightweight_test.hpp>

#include <algorithm>  // for transform
// #include <functional>  // IWYU pragma: keep  // for plus
#include <numeric>  // for accumulate

namespace multi = boost::multi;

namespace {
template<class Array2D>
auto trace_with_indices(Array2D const& arr) {
	typename Array2D::element sum{0};
	for(auto const i : arr.extent()) {  // NOLINT(altera-unroll-loops) testing loops
		sum += arr[i][i];               // cppcheck-suppress useStlAlgorithm ;
	}
	return sum;
}

template<class Array2D>
auto trace_with_diagonal(Array2D const& arr) {
	typename Array2D::element sum{0};
	for(auto const aii : arr.diagonal()) {  // NOLINT(altera-unroll-loops) testing loops
		sum += aii;                         // cppcheck-suppress useStlAlgorithm ;
	}
	return sum;
}

template<class Array2D>
auto trace_with_accumulate(Array2D const& arr) {
	return std::accumulate(arr.diagonal().begin(), arr.diagonal().end(), static_cast<typename Array2D::element>(0));
}
}  // end unnamed namespace

auto main() -> int {  // NOLINT(readability-function-cognitive-complexity,bugprone-exception-escape)
	// trace_test)
	{
		using int_element = multi::index;
		multi::array<int_element, 2> arr({5, 5}, 0);

		auto [is, js] = arr.extents();

		// NOLINTNEXTLINE(altera-unroll-loops) testing loops
		for(auto const i : is) {
			for(auto const j : js) {  // NOLINT(altera-unroll-loops) testing loops
				arr[i][j] = (10 * i) + j;
			}
		}

		auto const tr = trace_with_diagonal(arr);

		BOOST_TEST( tr == 00 + 11 + 22 + 33 + 44 );

		BOOST_TEST( trace_with_diagonal(arr) == trace_with_indices(arr) );
		BOOST_TEST( trace_with_diagonal(arr) == trace_with_accumulate(arr) );
	}

	// broadcasted
	{
		multi::array<int, 2> const arr = {
			{0, 1, 2},
			{4, 5, 6},
			{8, 9, 10},
		};

		BOOST_TEST( arr.diagonal().begin() != arr.diagonal().end() );
		BOOST_TEST( arr.diagonal().end() - arr.diagonal().begin() == 3 );
	}

	{
		multi::array<int, 2> arr({3, 3}, 0);
		std::fill(arr.diagonal().begin(), arr.diagonal().end(), 1);

		BOOST_TEST( arr[1][1] == 1 );
	}

	return boost::report_errors();
}
