// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// elements must be destroyed in the opposite order of their construction,
// both when an array is destroyed and when a constructor throws partway through
// (as for built-in arrays)

#include <boost/core/lightweight_test.hpp>

// TODO(correaa) enable in C++17, where constexpr constructors cannot contain a try-block and leak the buffer if an element constructor throws
#if (__cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L))

#include <boost/multi/array.hpp>  // for array

#include <algorithm>  // for equal
#include <stdexcept>  // for runtime_error
#include <vector>     // for vector

namespace multi = boost::multi;

namespace {

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#pragma clang diagnostic ignored "-Wexit-time-destructors"
#pragma clang diagnostic ignored "-Wglobal-constructors"
#endif

std::vector<int> constructed;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables) test log
std::vector<int> destroyed;    // NOLINT(cppcoreguidelines-avoid-non-const-global-variables) test log

#ifdef __clang__
#pragma clang diagnostic pop
#endif

int next_id  = 0;   // NOLINT(cppcoreguidelines-avoid-non-const-global-variables) test state
int throw_at = -1;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables) test state, id whose construction throws, -1 for never

void reset(int throw_at_id = -1) {
	constructed.clear();
	destroyed.clear();
	next_id  = 0;
	throw_at = throw_at_id;
}

class logged {
	int id_;

	static auto make_id_() -> int {
		if(next_id == throw_at) {
			throw std::runtime_error{"logged: construction failure"};
		}
		constructed.push_back(next_id);
		return next_id++;
	}

 public:
	logged() : id_{make_id_()} {}
	logged(logged const& /*other*/) : id_{make_id_()} {}
	logged(logged&&) = delete;

	auto operator=(logged const&) -> logged& = default;
	auto operator=(logged&&) -> logged&      = delete;

	~logged() { destroyed.push_back(id_); }
};

auto destroyed_in_reverse() -> bool {
	return constructed.size() == destroyed.size() && std::equal(constructed.rbegin(), constructed.rend(), destroyed.begin());
}

}  // end unnamed namespace

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	// destructor of a fully constructed array
	{
		reset();
		{
			multi::array<logged, 2> const arr({2, 3});
			BOOST_TEST( constructed.size() == 6 );
		}
		BOOST_TEST( destroyed_in_reverse() );
	}

	// default construction that throws partway through
	{
		reset(4);
		try {
			multi::array<logged, 2> const arr({2, 3});
			BOOST_TEST( false );                // not reached
		} catch(std::runtime_error const&) {  // NOLINT(bugprone-empty-catch) expected
		}
		BOOST_TEST( constructed.size() == 4 );
		BOOST_TEST( destroyed_in_reverse() );
	}

	// fill construction that throws partway through
	{
		reset();
		logged const value;  // id 0
		reset(4);
		next_id = 1;
		try {
			multi::array<logged, 2> const arr({2, 3}, value);
			BOOST_TEST( false );                // not reached
		} catch(std::runtime_error const&) {  // NOLINT(bugprone-empty-catch) expected
		}
		BOOST_TEST( constructed.size() == 3 );
		BOOST_TEST( destroyed_in_reverse() );
	}

	// copy construction that throws partway through
	{
		reset();
		multi::array<logged, 2> const source({2, 3});  // ids 0 to 5
		reset(10);
		next_id = 6;
		try {
			multi::array<logged, 2> const arr(source);
			BOOST_TEST( false );                // not reached
		} catch(std::runtime_error const&) {  // NOLINT(bugprone-empty-catch) expected
		}
		BOOST_TEST( constructed.size() == 4 );
		BOOST_TEST( destroyed_in_reverse() );
		reset();  // source is destroyed after this point, untracked
	}

	// // construction from a range of rows that throws in the second row, the completed first row must be destroyed too
	// {
	// 	reset();
	// 	multi::array<logged, 2> const source({2, 3});  // ids 0 to 5
	// 	reset(10);
	// 	next_id = 6;
	// 	try {
	// 		multi::array<logged, 2> const arr(source.begin(), source.end());
	// 		BOOST_TEST( false );                // not reached
	// 	} catch(std::runtime_error const&) {  // NOLINT(bugprone-empty-catch) expected
	// 	}
	// 	BOOST_TEST( constructed.size() == 4 );
	// 	BOOST_TEST( destroyed_in_reverse() );
	// 	reset();  // source is destroyed after this point, untracked
	// }

	return boost::report_errors();
}

#else

auto main() -> int { return boost::report_errors(); }

#endif
