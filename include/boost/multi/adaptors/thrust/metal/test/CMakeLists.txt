# Copyright 2026 Alfredo A. Correa
# Distributed under the Boost Software License, Version 1.0.
# https://www.boost.org/LICENSE_1_0.txt

# Multi with Thrust-Metal (Thrust backend for Apple GPUs), https://gitlab.com/correaa/thrust-metal
# There is no Metal-specific adaptor header: Multi uses Thrust-Metal's allocator and pointers directly.
#
# By default both dependencies are downloaded, to use local copies:
#   -DFETCHCONTENT_SOURCE_DIR_THRUST_METAL=<thrust-metal source tree>
#   -DThrust_DIR=<CCCL source tree or prefix>/lib/cmake/thrust
#
# CCCL must include https://github.com/NVIDIA/cccl/pull/13180 (main since 2026-12-11, after 3.6.1), by which
# std::pointer_traits rebinds thrust::metal::pointer<T> to const correctly; Multi needs it for const arrays.

cmake_minimum_required(VERSION 3.24)
project(
	boost-multi-adaptor-thrust-metal-test
	VERSION 0.1
	LANGUAGES CXX OBJCXX  # Thrust-Metal's runtime is Objective-C++
)

if(NOT APPLE)
	message(FATAL_ERROR "ENABLE_METAL needs macOS, Thrust-Metal uses Apple's Metal framework")
endif()

find_package(Boost CONFIG REQUIRED)  # tests require Boost.Core LightweightTest

include(FetchContent)

find_package(Thrust CONFIG QUIET)
if(NOT Thrust_FOUND)
	message(STATUS "Cannot find Thrust in the system, fetching from CCCL")
	FetchContent_Declare(
		cccl-metal  # not `cccl-cmake`, the OMP tests use that name for another version
		URL https://github.com/NVIDIA/cccl/archive/e5fc8d4e1514fd1c8dcb8e95e031ad636284b561.tar.gz  # main of 2026-12-19, TODO(correaa) use the tag of the first release with #13180
		SOURCE_SUBDIR lib/cmake/thrust  # has no CMakeLists.txt: only download, find_package does the rest
	)
	FetchContent_MakeAvailable(cccl-metal)
	set(Thrust_DIR "${cccl-metal_SOURCE_DIR}/lib/cmake/thrust")  # also for the find_package in Thrust-Metal
	find_package(Thrust CONFIG REQUIRED)
endif()

# the version is not enough: main was already 3.7.0 before #13180, which introduced this header
find_file(MULTI_CCCL_POINTER_TRAITS cuda/std/__fwd/pointer_traits.h PATHS ${_libcudacxx_INCLUDE_DIR} NO_DEFAULT_PATH NO_CACHE)
if(Thrust_VERSION VERSION_LESS 3.7 OR NOT MULTI_CCCL_POINTER_TRAITS)
	message(FATAL_ERROR "The Thrust-Metal tests need CCCL 3.7 with https://github.com/NVIDIA/cccl/pull/13180, found ${Thrust_VERSION} in ${Thrust_DIR}")
endif()

FetchContent_Declare(
	thrust_metal
	GIT_REPOSITORY git@gitlab.com:correaa/thrust-metal.git  # SSH while the repository is private
	GIT_TAG main
)
FetchContent_MakeAvailable(thrust_metal)

# Thrust's own systems are sequential; the Metal system is selected by the pointers of the arrays
thrust_create_target(ThrustMetalHost HOST CPP DEVICE CPP)

include(CTest)
enable_testing()

set(TEST_SRCS
	array.cpp
	reduce_by_index.cpp
	speed.cpp
)

foreach(TEST_FILE ${TEST_SRCS})
	set(TEST_EXE "thrust_metal_${TEST_FILE}.x")
	add_executable(${TEST_EXE} ${TEST_FILE})
	target_link_libraries(${TEST_EXE} PRIVATE multi thrust_metal::thrust_metal ThrustMetalHost Boost::headers)
	add_test(NAME ${TEST_EXE} COMMAND $<TARGET_FILE:${TEST_EXE}>)
endforeach()

set_tests_properties(thrust_metal_speed.cpp.x PROPERTIES RUN_SERIAL TRUE)

# optional, to compare with Thrust's OpenMP system; in macOS: brew install libomp, and -DOpenMP_ROOT=/opt/homebrew/opt/libomp
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
	target_link_libraries(thrust_metal_speed.cpp.x PRIVATE OpenMP::OpenMP_CXX)
endif()
