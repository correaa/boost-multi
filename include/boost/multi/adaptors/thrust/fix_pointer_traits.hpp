// Copyright 2021-2026 Alfredo A. Correa

#ifndef BOOST_MULTI_ADAPTORS_THRUST_FIX_POINTER_TRAITS_HPP
#define BOOST_MULTI_ADAPTORS_THRUST_FIX_POINTER_TRAITS_HPP
// #pragma once

#include <thrust/memory.h>

#include <memory>       // for std::pointer_traits
#include <type_traits>  // for std::add_lvalue_reference_t

namespace boost::multi::detail {
template<class Ref, class U> struct rebind_reference {
	using type = Ref;
};

template<class T, class U> struct rebind_reference<T&, U> {
	using type = std::add_lvalue_reference_t<U>;  // void stays void
};

// thrust provides tagged_reference<void [const], Tag>, same as thrust's own rebind_pointer produces
template<class T, class Tag, class U> struct rebind_reference<::thrust::tagged_reference<T, Tag>, U> {
	using type = ::thrust::tagged_reference<U, Tag>;
};
}  // namespace boost::multi::detail

// CCCL main (after 3.7.0, NVIDIA/cccl#13180, still reporting CCCL_VERSION 3007000) specializes
// std::pointer_traits<thrust::pointer<...>> itself, with a cv-correct rebind; defining ours too is a redefinition.
// That change introduced <cuda/std/__fwd/pointer_traits.h> (included by thrust/detail/pointer.h), so its guard detects it.
#ifndef _CUDA_STD___FWD_POINTER_TRAITS_H
template<class T, class Tag, class Ref, class Derived>
struct std::pointer_traits<::thrust::pointer<T, Tag, Ref, Derived>> {  // NOLINT(cert-dcl58-cpp) to specialize pointer traits
	using element_type    = T;
	using pointer         = ::thrust::pointer<T, Tag, Ref, Derived>;
	using difference_type = typename ::thrust::pointer<T, Tag, Ref, Derived>::difference_type;

	template<class U>
	using rebind = ::thrust::pointer<
		U, Tag,
		typename boost::multi::detail::rebind_reference<Ref, U>::type,
		Derived>;
};
#endif

#endif
