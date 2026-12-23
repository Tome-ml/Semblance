cmake_minimum_required(VERSION 3.22)
project(Consumer LANGUAGES CXX)

if(DEFINED EXACT_VERSION)
  find_package(Semblance ${EXACT_VERSION} EXACT CONFIG REQUIRED
    NO_DEFAULT_PATH PATHS ${CMAKE_PREFIX_PATH}
  )
else()
  find_package(Semblance CONFIG REQUIRED)
endif()

file(REAL_PATH "${Semblance_DIR}/../../.." prefix)
file(REAL_PATH "${CMAKE_PREFIX_PATH}" expected)
if(NOT prefix STREQUAL expected)
  message(FATAL_ERROR "Found a different Semblance SDK")
endif()

get_target_property(library Semblance::semblance IMPORTED_LOCATION_RELEASE)
get_target_property(headers Semblance::semblance INTERFACE_INCLUDE_DIRECTORIES)
foreach(path IN LISTS library headers)
  file(REAL_PATH "${path}" resolved)
  cmake_path(IS_PREFIX expected "${resolved}" NORMALIZE installed)
  if(NOT installed)
    message(FATAL_ERROR "SDK refers outside the relocated prefix: ${path}")
  endif()
endforeach()

set(license_dir "${Semblance_DIR}")
if(EXISTS "${prefix}/LICENSE")
  set(license_dir "${prefix}")
endif()
configure_file("${license_dir}/LICENSE" "${CMAKE_CURRENT_BINARY_DIR}/LICENSE" COPYONLY)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE Semblance::semblance)

enable_testing()
add_test(NAME consumer COMMAND consumer)
