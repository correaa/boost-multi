cmake_minimum_required(VERSION 3.18)  # 3.18 for LAPACK::LAPACK

project(
	boost-multi-adaptor-lapack
	VERSION 0.1
	LANGUAGES CXX
)

add_library(multi-lapack INTERFACE)

find_package(LAPACK REQUIRED)

foreach(lib ${LAPACK_LIBRARIES})
	# https://cmake.org/cmake/help/latest/module/FindBLAS.html#blas-lapack-vendors
	if(${lib} MATCHES "mkl")
		message("Some LAPACK found matches MKL")
		target_compile_definitions(multi-lapack INTERFACE _MULTI_USING_LAPACK_MKL)
	endif()
	if(${lib} MATCHES "hpc_sdk")
		message("Some LAPACK found matches hpc_sdk (nvhpc)")  # nvhpc may still use a different version of BLAS
		# add_definitions(-DBLAS_DOT_RETURNS_VOID)
		# target_compile_definitions(multi INTERFACE BLAS_DOT_RETURNS_VOID)
	endif()
	if(${lib} MATCHES "Accelerate")
		message("Some LAPACK found matches Accelerate (Apple) [beware of sdot and snrm2 bugs]")
	endif()
endforeach()


target_link_libraries(multi-lapack INTERFACE multi LAPACK::LAPACK)

target_compile_options(multi-lapack INTERFACE
	$<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>,$<CUDA_COMPILER_ID:Clang>>:-Wno-c++98-compat-pedantic>  # e.g. trailing comma in enum (filling.hpp) under -Weverything
)

# target_compile_options(multi-lapack INTERFACE
# $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:AppleClang>,$<CUDA_COMPILER_ID:Clang>>:
# 	-Wno-c++17-extensions
# 	-Wno-c++98-compat -Wno-c++98-compat-bind-to-temporary-copy
# 	-Wno-padded
# 	$<$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,21>:-Wno-nrvo>
# 	$<$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,21>:-Wno-unsafe-buffer-usage-in-libc-call>
# 	$<$<VERSION_GREATER_EQUAL:$<CXX_COMPILER_VERSION>,12>:-Wno-pre-c++17-compat>
# >
# )


add_subdirectory(./test)
