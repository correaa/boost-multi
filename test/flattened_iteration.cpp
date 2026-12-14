// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// Iterating flattened() views whose segments are not contiguous: the end is
// reachable with ++, iterators have a distance, and they move backward across
// segments, so standard algorithms take them.

#include <boost/multi/array.hpp>  // for array, subarray, flattened

#include <boost/core/lightweight_test.hpp>

#include <algorithm>  // for fill, count, copy
#include <cstddef>    // for ptrdiff_t
#include <iterator>   // for distance, prev, next
#include <numeric>    // for accumulate, iota
#include <vector>     // for vector

namespace multi = boost::multi;

auto main() -> int {  // NOLINT(readability-function-cognitive-complexity,bugprone-exception-escape)
	// a 2x3 view with a gap between rows (outer stride 5)
	{
		multi::array<int, 2> big({2, 5}, 0);
		std::iota(big.elements().begin(), big.elements().end(), 0);  // big[i][j] == 5 i + j

		auto&& view = big({0, 2}, {0, 3});
		auto&& flat = view.flattened();

		int count = 0;
		// iterate with ++ up to end() on purpose
		for(auto it = flat.begin(); it != flat.end(); ++it) {  // NOLINT(altera-unroll-loops,altera-id-dependent-backward-branch)
			++count;
		}
		BOOST_TEST( count == 6 );

		BOOST_TEST( flat.end() - flat.begin() == 6 );
		BOOST_TEST( std::distance(flat.begin(), flat.end()) == 6 );
		BOOST_TEST( flat.begin() + 6 == flat.end() );
		BOOST_TEST( flat.begin() + 3 != flat.end() );
		BOOST_TEST( (flat.begin() + 4) - (flat.begin() + 1) == 3 );

		std::vector<int> copied(6);
		std::copy(flat.begin(), flat.end(), copied.begin());  // NOLINT(modernize-use-ranges,llvm-use-ranges) for C++20
		BOOST_TEST(( copied == std::vector<int>{0, 1, 2, 5, 6, 7} ));

		// backward, across the segment boundary
		BOOST_TEST( *std::prev(flat.end()) == 7 );
		BOOST_TEST( *(flat.begin() + 3 - 1) == 2 );
		auto it = flat.begin() + 4;
		--it;
		--it;
		BOOST_TEST( *it == 2 );
		BOOST_TEST( *(flat.end() - 6) == 0 );

		std::fill(flat.begin(), flat.end(), -1);  // NOLINT(modernize-use-ranges,llvm-use-ranges) for C++20
		BOOST_TEST( std::count(big.elements().begin(), big.elements().end(), -1) == 6 );
		BOOST_TEST( big[0][3] == 3 );  // the gap is untouched
		BOOST_TEST( big[1][4] == 9 );
	}

	// a row of a tiled array: (2, 2, 3, 2) storage seen as (2, 3, 2, 2), then a row of
	// the flattened view, flattened again (two segments of 2, 6 elements apart)
	{
		multi::array<int, 4> tiles({2, 2, 3, 2});
		std::iota(tiles.elements().begin(), tiles.elements().end(), 0);

		auto&& rows = tiles.rotated().transposed().unrotated().flattened();  // (6, 2, 2)
		auto&& row  = rows[1].flattened();

		std::vector<std::ptrdiff_t> offsets;
		for(auto const& elem : row) {  // NOLINT(altera-unroll-loops)
			offsets.push_back(&elem - tiles.data_elements());  // cppcheck-suppress useStlAlgorithm
		}
		BOOST_TEST(( offsets == std::vector<std::ptrdiff_t>{2, 3, 8, 9} ));
		BOOST_TEST( row.end() - row.begin() == 4 );
		BOOST_TEST( std::accumulate(row.begin(), row.end(), 0) == 2 + 3 + 8 + 9 );
	}

	// contiguous segments: unchanged
	{
		multi::array<int, 2> arr = {
			{1, 2, 3},
			{4, 5, 6},
		};
		auto&& flat = arr.flattened();
		BOOST_TEST( flat.end() - flat.begin() == 6 );
		BOOST_TEST( std::accumulate(flat.begin(), flat.end(), 0) == 21 );
		BOOST_TEST( *std::prev(flat.end()) == 6 );
	}

	return boost::report_errors();
}
