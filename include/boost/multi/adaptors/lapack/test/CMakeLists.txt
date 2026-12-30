cmake_minimum_required(VERSION 3.10)

if(ENABLE_CUDA)
	enable_language(CUDA)
endif()

# project(
#   boost-multi-adaptors-lapack-test
#   VERSION 0.1
#   LANGUAGES CXX
# )

find_package(Boost REQUIRED NO_MODULE)

enable_testing()
include(CTest)

add_executable(getrf.cpp.x getrf.cpp)
add_executable(geqrf.cpp.x geqrf.cpp)
add_executable(potrf.cpp.x potrf.cpp)
add_executable(svd.cpp.x svd.cpp)

if(ENABLE_CUDA)
    set_source_files_properties(potrf.cpp PROPERTIES LANGUAGE CUDA)
endif()

target_link_libraries(getrf.cpp.x PUBLIC  multi-lapack Boost::boost)
target_link_libraries(geqrf.cpp.x PUBLIC  multi-lapack Boost::boost)
target_link_libraries(potrf.cpp.x PRIVATE multi-lapack Boost::boost)
target_link_libraries(svd.cpp.x   PUBLIC  multi-lapack Boost::boost)

add_test(NAME getrf.cpp.x COMMAND $<TARGET_FILE:getrf.cpp.x>)
add_test(NAME geqrf.cpp.x COMMAND $<TARGET_FILE:geqrf.cpp.x>)
add_test(NAME potrf.cpp.x COMMAND $<TARGET_FILE:potrf.cpp.x>)
add_test(NAME svd.cpp.x   COMMAND $<TARGET_FILE:svd.cpp.x>  )
