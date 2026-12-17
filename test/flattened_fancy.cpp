// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// flattened() over a fancy pointer: the two-level layout keeps the array's
// pointer type (it used to store the base as void*, which a fancy pointer
// does not convert to).

#include <boost/multi/array.hpp>  // for array_ref, flattened

#include <boost/core/lightweight_test.hpp>

#include <cstddef>      // for ptrdiff_t
#include <iterator>     // for random_access_iterator_tag
#include <numeric>      // for iota
#include <type_traits>  // for enable_if_t, is_convertible

namespace multi = boost::multi;

#ifdef __CUDACC__
	#define FANCY_HD __host__ __device__  // NOLINT(cppcoreguidelines-macro-usage) the array's members that use the pointer are host-device
#else
	#define FANCY_HD  // NOLINT(cppcoreguidelines-macro-usage)
#endif

namespace test_fancy {  // named, not unnamed: unused operators would warn under nvcc

// a pointer-like class with no conversion to void* (as distributed or device pointers)
template<class T>
class fancy_ptr {
	T* impl_ = nullptr;

	template<class>
	friend class fancy_ptr;

 public:
	using element_type      = T;
	using value_type        = std::remove_cv_t<T>;
	using difference_type   = std::ptrdiff_t;
	using pointer           = fancy_ptr;
	using reference         = T&;
	using iterator_category = std::random_access_iterator_tag;

	template<class U>
	using rebind = fancy_ptr<U>;

	fancy_ptr() = default;
	FANCY_HD explicit fancy_ptr(T* impl) : impl_{impl} {}

	template<class U, std::enable_if_t<std::is_convertible_v<U*, T*>, int> = 0>  // NOLINT(modernize-use-constraints) for C++17
	// cppcheck-suppress noExplicitConstructor ; to const, like raw pointers
	FANCY_HD fancy_ptr(fancy_ptr<U> const& other) : impl_{other.impl_} {}  // NOLINT(google-explicit-constructor,hicpp-explicit-conversions)

	FANCY_HD auto operator*() const -> T& { return *impl_; }
	FANCY_HD auto operator[](difference_type n) const -> T& { return impl_[n]; }  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)

	FANCY_HD auto operator+=(difference_type n) -> fancy_ptr& {
		impl_ += n;  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		return *this;
	}
	FANCY_HD auto operator-=(difference_type n) -> fancy_ptr& {
		impl_ -= n;  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		return *this;
	}
	FANCY_HD auto operator++() -> fancy_ptr& { return *this += 1; }
	FANCY_HD auto operator--() -> fancy_ptr& { return *this -= 1; }

	friend FANCY_HD auto operator+(fancy_ptr ptr, difference_type n) { return ptr += n; }
	friend FANCY_HD auto operator+(difference_type n, fancy_ptr ptr) { return ptr += n; }
	friend FANCY_HD auto operator-(fancy_ptr ptr, difference_type n) { return ptr -= n; }
	friend FANCY_HD auto operator-(fancy_ptr const& a, fancy_ptr const& b) -> difference_type { return a.impl_ - b.impl_; }

	friend FANCY_HD auto operator==(fancy_ptr const& a, fancy_ptr const& b) -> bool { return a.impl_ == b.impl_; }
	friend FANCY_HD auto operator!=(fancy_ptr const& a, fancy_ptr const& b) -> bool { return a.impl_ != b.impl_; }
	friend FANCY_HD auto operator<(fancy_ptr const& a, fancy_ptr const& b) -> bool { return a.impl_ < b.impl_; }

	FANCY_HD explicit operator bool() const { return impl_ != nullptr; }

	FANCY_HD auto get() const -> T* { return impl_; }
};

}  // end namespace test_fancy

using test_fancy::fancy_ptr;

#undef FANCY_HD

auto main() -> int {  // NOLINT(readability-function-cognitive-complexity,bugprone-exception-escape)
	static_assert(!std::is_convertible_v<fancy_ptr<int>, void*>);

	int data[2][5] = {};                          // NOLINT(cppcoreguidelines-avoid-c-arrays,hicpp-avoid-c-arrays,modernize-avoid-c-arrays) test raw memory
	std::iota(&data[0][0], &data[0][0] + 10, 0);  // data[i][j] == 5 i + j  NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)

	multi::array_ref<int, 2, fancy_ptr<int>> arr(fancy_ptr<int>{&data[0][0]}, {2, 5});
	BOOST_TEST( arr[1][2] == 7 );

	// contiguous rows
	{
		auto&& flat = arr.flattened();
		auto   it   = flat.begin();
		BOOST_TEST( *it == 0 );
		BOOST_TEST( *(it + 4) == 4 );
		BOOST_TEST( *(it + 5) == 5 );
		BOOST_TEST( (it + 7).base().get() == &data[1][2] );
		BOOST_TEST( it.segment() == arr[0] );
		BOOST_TEST( (it + 6).segment() == arr[1] );
	}

	// a 2x3 view with a gap between rows
	{
		auto&& flat = arr({0, 2}, {0, 3}).flattened();
		auto   it   = flat.begin();
		BOOST_TEST( *(it + 2) == 2 );
		BOOST_TEST( *(it + 3) == 5 );  // next row, skipping the gap
		BOOST_TEST( *(it + 5) == 7 );

		*(it + 4) = 99;
		BOOST_TEST( data[1][1] == 99 );
	}

	// through a const view
	{
		auto const& carr = arr;
		auto&&      flat = carr.flattened();
		BOOST_TEST( *(flat.begin() + 6) == 99 );
	}

	return boost::report_errors();
}
