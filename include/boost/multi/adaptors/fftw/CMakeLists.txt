cmake_minimum_required(VERSION 3.11)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

find_package(PkgConfig)
if(PKG_CONFIG_FOUND)
	pkg_search_module(
		FFTW
		fftw3
		IMPORTED_TARGET
	)
	if(FFTW_FOUND)
		# include_directories(PkgConfig::FFTW) this seems to be always incorrect
		link_libraries(PkgConfig::FFTW)
		add_library(multi_fftw3 INTERFACE)
		target_link_libraries(multi_fftw3 INTERFACE PkgConfig::FFTW)

		include_directories(${CMAKE_BINARY_DIR})

		add_subdirectory(test)
#       add_subdirectory(mpi)
	else()
		message(WARNING "Cannot find FFTW, FFTW-adaptor will not be tested. If you want this feature install FFTW, for example please run:"
		                "\n    sudo apt install pkg-config libfftw3-dev"
		                "\n    sudo dnf install fftw-devel  # in Fedora"
						"\n    brew install fftw pkgconf")
	endif()
else()
	message(WARNING "Cannot find PkgConfig and/or FFTW, FFTW-adaptor will not be tested. If you want this feature install PkgConfig and FFTW, for example please run:"
					"\n    sudo apt install pkg-config libfftw3-dev"
					"\n    sudo dnf install fftw-devel  # in Fedora"
					"\n    vcpkg install pkgconf fftw3  # on Windows, then configure CMake with -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake")

	find_package(FFTW3 COMPONENTS fftw3)  # or find_package(FFTW3 COMPONENTS fftw3f fftw3) for specific components

	if(FFTW3_FOUND AND TARGET FFTW3::fftw3)
		message(WARNING "Found FFTW3")
		add_library(multi_fftw3 INTERFACE)
		target_link_libraries(multi_fftw3 INTERFACE FFTW3::fftw3)
		add_subdirectory(test)
	elseif(FFTW3_FOUND)  # a FFTW3 package was found (e.g. only the single precision fftw3f), but not the double precision target FFTW3::fftw3
		message(WARNING "Found FFTW3 at ${FFTW3_DIR} but not its double precision library (target FFTW3::fftw3), FFTW3-adaptor will not be tested. If you want this feature install the double precision FFTW, for example please run:"
						"\n    sudo apt install libfftw3-dev"
						"\n    sudo dnf install fftw-devel  # in Fedora"
						"\n    brew install fftw  # in macOS"
						"\n    vcpkg install fftw3  # on Windows, then configure CMake with -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake"
						"\nor, if building FFTW from source, configure it with CMake (not autotools) so it installs FFTW3Config.cmake with the FFTW3::fftw3 target:"
						"\n    cmake -S fftw-3.3.10 -B build -DENABLE_FLOAT=OFF && cmake --build build && cmake --install build")
	else()
		message(WARNING "Cannot find FFTW3, FFTW3-adaptor will not be tested. If you want this feature install PkgConfig and FFTW, for example please run:"
						"\n    sudo apt install libfftw3-dev"
						"\n    sudo dnf install fftw-devel  # in Fedora"
						"\n    C:/vcpkg/vcpkg install fftw3  # on Windows")
	endif()
endif()
