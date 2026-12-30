#include <boost/multi/adaptors/thrust.hpp>
#include <boost/multi/array.hpp>

auto main() -> int {
    multi::array<double, 2> h({4, 3});
	for(int i = 0; i != 12; ++i) { h.data_elements()[i] = i; }  // the column 1 is 1 4 7 10

	multi::array<double, 2, thrust::cuda::allocator<double>> d({4, 3});
	d = h;
}
