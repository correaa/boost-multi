// Copyright 2026 Alfredo A. Correa
// Distributed under the Boost Software License, Version 1.0.
// https://www.boost.org/LICENSE_1_0.txt

// Are Multi arrays in Metal memory faster than the CPU? Element-wise operations on N x N arrays:
//   cpu 1     plain loop over a normal multi::array (vectorized by the compiler)
//   cpu all   the same loop, split among all cores (Grand Central Dispatch)
//   omp       Thrust algorithm with thrust::omp::par over a normal multi::array, if OpenMP is available;
//             with all cores or only the fast ones, whatever is better (its loops give the same work to all threads)
//   metal     Thrust algorithm over a multi::array with thrust::metal::allocator
//
// Times are the best of many runs, and include launching the kernel and waiting for it; compiling it is not included.
// Meaningful only with optimization. The test checks the results and that the GPU was used, not who wins.

#include <boost/multi/array.hpp>

#include <boost/core/lightweight_test.hpp>

#include <thrust/system/metal/execution_policy.h>
#include <thrust/system/metal/memory.h>

#if defined(_OPENMP)
#include <thrust/system/omp/execution_policy.h>

#include <omp.h>
#include <sys/sysctl.h>  // for sysctlbyname
#endif

#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/transform.h>

#include <dispatch/dispatch.h>  // for dispatch_apply_f

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <limits>
#include <thread>

namespace multi = boost::multi;

namespace {

template<class T> using cpu_array   = multi::array<T, 2>;
template<class T> using metal_array = multi::array<T, 2, thrust::metal::allocator<T>>;

using complex = std::complex<float>;

// best time in microseconds, after a warm-up (pages touched, kernel compiled)
template<class F>
auto best_us(F const& fun) -> double {
	using clock = std::chrono::steady_clock;
	fun();

	double     best  = std::numeric_limits<double>::max();
	auto const start = clock::now();
	for(int rep = 0; rep < 10 || (rep < 1000 && clock::now() - start < std::chrono::milliseconds{50}); ++rep) {
		auto const before = clock::now();
		fun();
		best = std::min(best, std::chrono::duration<double, std::micro>(clock::now() - before).count());
	}
	return best;
}

// calls body(first, last) on pieces of [0, n) from all cores
template<class Body>
void parallel(std::ptrdiff_t n, Body const& body) {
	struct context {
		Body const&    body;
		std::ptrdiff_t n;
		std::ptrdiff_t pieces;
	} ctx{body, n, std::min(n, static_cast<std::ptrdiff_t>(4 * std::thread::hardware_concurrency()))};

	dispatch_apply_f(static_cast<std::size_t>(ctx.pieces), DISPATCH_APPLY_AUTO, &ctx, [](void* ptr, std::size_t idx) {
		auto const& self  = *static_cast<context const*>(ptr);
		auto const  piece = static_cast<std::ptrdiff_t>(idx);
		self.body(self.n * piece / self.pieces, self.n * (piece + 1) / self.pieces);
	});
}

struct omp_time {
	double us;
	int    threads;
};

// best time of Thrust's OpenMP system
template<class F>
auto best_omp([[maybe_unused]] F const& fun) -> omp_time {
	omp_time ret{std::numeric_limits<double>::infinity(), 0};
#if defined(_OPENMP)
	int         fast_cores = 0;
	std::size_t bytes      = sizeof(fast_cores);
	if(sysctlbyname("hw.perflevel0.physicalcpu", &fast_cores, &bytes, nullptr, 0) != 0) { fast_cores = omp_get_num_procs(); }

	for(int const threads : {omp_get_num_procs(), fast_cores}) {
		omp_set_num_threads(threads);
		auto const us = best_us([&] { fun(thrust::omp::par); });
		if(us < ret.us) { ret = {us, threads}; }
		omp_pause_resource_all(omp_pause_soft);  // ends the threads, they would keep spinning during the next measurements
	}
#endif
	return ret;
}

// cpu_body(first, last) computes a piece of the result, omp_fun(policy) and metal_fun() all of it
template<class T, class CpuBody, class OmpFun, class MetalFun>
void compare(char const* name, cpu_array<T>& cpu_res, metal_array<T> const& metal_res, CpuBody const& cpu_body, OmpFun const& omp_fun, MetalFun const& metal_fun) {
	auto const n = static_cast<std::ptrdiff_t>(cpu_res.num_elements());

	auto const one = best_us([&] { cpu_body(std::ptrdiff_t{0}, n); });
	auto const all = best_us([&] { parallel(n, cpu_body); });

	auto const before = thrust::metal::dispatches();
	auto const metal  = best_us(metal_fun);
	BOOST_TEST( thrust::metal::dispatches() > before );

	// exact: the values used are small integers
	auto const right = [&] { return std::equal(cpu_res.data_elements(), cpu_res.data_elements() + n, thrust::raw_pointer_cast(metal_res.data_elements())); };
	BOOST_TEST( right() );

#if defined(_OPENMP)
	std::fill_n(cpu_res.data_elements(), n, T{});  // so the result checked is the one of OpenMP
#endif
	auto const omp = best_omp(omp_fun);
	BOOST_TEST( right() );

	auto const cpu = std::min({one, all, omp.us});
	std::printf(
		"%-10s %5td^2 %8.2f MiB %11.1f %11.1f %11.1f (%2d) %11.1f %9.2fx %9.2fx %9.2fx\n",
		name, static_cast<std::ptrdiff_t>(cpu_res.size()), static_cast<double>(n) * sizeof(T) / (1024.0 * 1024.0),
		one, all, omp.us, omp.threads, metal, one / metal, omp.us / metal, cpu / metal
	);
}

template<class T>
struct arrays {
	cpu_array<T>   a, b, c;
	metal_array<T> ma, mb, mc;

	explicit arrays(multi::ssize_t size) : a({size, size}), b({size, size}), c({size, size}), ma({size, size}), mb({size, size}), mc({size, size}) {
		for(std::ptrdiff_t i = 0; i != static_cast<std::ptrdiff_t>(a.num_elements()); ++i) {
			a.data_elements()[i] = ma.data_elements()[i] = T(static_cast<float>(i % 1000));
			b.data_elements()[i] = mb.data_elements()[i] = T(static_cast<float>(i % 7));
		}
	}
};

void run_float(multi::ssize_t size) {
	arrays<float> s(size);

	auto const* const a = s.a.data_elements();
	auto const* const b = s.b.data_elements();
	auto* const       c = s.c.data_elements();

	auto const ma = s.ma.data_elements();
	auto const mb = s.mb.data_elements();
	auto const mc = s.mc.data_elements();
	auto const n  = static_cast<std::ptrdiff_t>(s.a.num_elements());

	compare("fill", s.c, s.mc,
		[=](auto first, auto last) { std::fill(c + first, c + last, 3.0F); },
		[=](auto const& policy) { thrust::fill_n(policy, c, n, 3.0F); },
		[=] { thrust::fill_n(mc, n, 3.0F); }
	);
	compare("copy", s.c, s.mc,
		[=](auto first, auto last) { std::copy(a + first, a + last, c + first); },
		[=](auto const& policy) { thrust::copy_n(policy, a, n, c); },
		[=] { thrust::copy_n(ma, n, mc); }
	);
	compare("a + b", s.c, s.mc,
		[=](auto first, auto last) { std::transform(a + first, a + last, b + first, c + first, std::plus<float>{}); },
		[=](auto const& policy) { thrust::transform(policy, a, a + n, b, c, std::plus<float>{}); },
		[=] { thrust::transform(thrust::metal::par, ma, ma + n, mb, mc, std::plus<float>{}); }
	);
}

void run_complex(multi::ssize_t size) {
	arrays<complex> s(size);

	auto const* const a = s.a.data_elements();
	auto const* const b = s.b.data_elements();
	auto* const       c = s.c.data_elements();

	auto const ma = s.ma.data_elements();
	auto const mb = s.mb.data_elements();
	auto const mc = s.mc.data_elements();
	auto const n  = static_cast<std::ptrdiff_t>(s.a.num_elements());

	// not std::complex's operator*, its checks for NaN prevent vectorization and the kernel does not have them
	auto const multiply = [](complex x, complex y) {
		return complex{x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real()};
	};
	compare("a * b cplx", s.c, s.mc,
		[=](auto first, auto last) { std::transform(a + first, a + last, b + first, c + first, multiply); },
		[=](auto const& policy) { thrust::transform(policy, a, a + n, b, c, multiply); },
		[=] { thrust::transform(thrust::metal::par, ma, ma + n, mb, mc, std::multiplies<complex>{}); }
	);
}

}  // end unnamed namespace

auto main() -> int {  // NOLINT(bugprone-exception-escape)
	std::printf("%s, %u CPU threads\n", thrust::metal::device_name(), std::thread::hardware_concurrency());
	std::printf("%-10s %7s %12s %11s %11s %16s %11s %10s %10s %10s\n", "", "size", "result", "cpu 1 [us]", "cpu all [us]", "omp [us] (thr)", "metal [us]", "vs cpu 1", "vs omp", "vs best cpu");

	auto const old_threshold = thrust::metal::dispatch_threshold(0);  // the GPU for any size, to see where it starts to win

	for(multi::ssize_t const size : {128, 512, 1024, 2048, 4096, 8192}) {
		run_float(size);
		run_complex(size);
	}

	thrust::metal::dispatch_threshold(old_threshold);
	std::printf("(by default thrust::metal uses the GPU for results of %.0f MiB or more)\n", static_cast<double>(old_threshold) / (1024.0 * 1024.0));

	return boost::report_errors();
}
