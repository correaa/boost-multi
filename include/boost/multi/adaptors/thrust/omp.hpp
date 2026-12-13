// Copyright 2018-2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

#ifndef BOOST_MULTI_ADAPTORS_THRUST_OMP_HPP
#define BOOST_MULTI_ADAPTORS_THRUST_OMP_HPP

#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX  // workaround for CCCL's OMP backend (CCCL 3.3+) on Windows
#endif

#include <boost/multi/array.hpp>

#include <thrust/system/omp/memory.h>  // for ::thrust::omp::allocator
#include <boost/multi/adaptors/thrust/fix_pointer_traits.hpp>  // const rebind of thrust::omp::pointer (std::pointer_traits keeps the mutable reference)

// thrust::transform/for_each pick a backend via ADL on the iterators' tag type, found only among
// overloads already declared in the translation unit. The OpenMP-tagged overloads live in
// thrust/system/omp/detail/{transform,for_each}.h, pulled in transitively only by this header
// (not by omp/memory.h above, and not by omp/detail/execution_policy.h alone): without it, calling
// thrust::transform on a multi::thrust::omp::array with no explicit execution policy silently
// resolves to the generic (serial) overload instead of the OpenMP one, with no error or warning.
#include <thrust/system/omp/execution_policy.h>
#include <type_traits>

namespace boost::multi::thrust::omp {
	template<class T, multi::dimensionality_type D> using array = multi::array<T, D, ::thrust::omp::allocator<T>>;
}  // end namespace boost::multi::thrust::omp

#endif  // BOOST_MULTI_ADAPTORS_THRUST_OMP_HPP
