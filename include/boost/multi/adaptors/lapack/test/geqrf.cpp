// Copyright 2019-2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#include <boost/multi/adaptors/lapack/geqrf.hpp>

#include <boost/multi/array.hpp>

#include <boost/core/lightweight_test.hpp>

#include <algorithm>
// IWYU pragma: no_include <memory>  // for std::allocator

namespace multi = boost::multi;

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	multi::array<double, 2> AA = {
		{1.0, 2.0, 3.0},
		{4.0, 5.0, 6.0},
		{7.0, 8.0, 9.0},
	};

	multi::array<double, 1> TAU(std::min(AA.size(), (~AA).size()));

	multi::lapack::geqrf(AA, TAU);

	return boost::report_errors();
}
