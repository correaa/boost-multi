cmake_minimum_required(VERSION 3.11)

project(
	boost-multi-adaptors-hipfft-test
	VERSION 0.1
	LANGUAGES CXX
)

enable_language(HIP)
find_package(hipFFT REQUIRED)

# multi_fftw3 is defined in adaptors/fftw (via pkg-config, or FFTW3's CMake package, e.g. from vcpkg), only when FFTW is found
if(NOT TARGET multi_fftw3)
	message(FATAL_ERROR "Could not find FFTW, needed by the hipFFT test. On Ubuntu/Debian install it with:\n  sudo apt-get install pkg-config libfftw3-dev\n(on Fedora/RHEL: sudo dnf install fftw-devel; on Windows: vcpkg install fftw3).")
endif()

enable_testing()
include(CTest)

# include_directories(${CMAKE_BINARY_DIR})

add_executable(hipfft.cpp.x hipfft.cpp)
set_source_files_properties(hipfft.cpp PROPERTIES LANGUAGE HIP)

# target_link_libraries(${TEST_EXE} PRIVATE multi)
target_link_libraries(hipfft.cpp.x PRIVATE hip::hipfft multi_fftw3 multi)

add_test(NAME hipfft.cpp.x COMMAND $<TARGET_FILE:hipfft.cpp.x>)

