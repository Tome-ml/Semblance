cmake_minimum_required(VERSION 3.22)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS pyproject.toml)
file(STRINGS pyproject.toml package_version REGEX "^version = ")
if(NOT package_version MATCHES "^version = \"((0|[1-9][0-9]*)[.](0|[1-9][0-9]*)[.](0|[1-9][0-9]*))\"$")
  message(FATAL_ERROR "Expected a stable major.minor.patch version in pyproject.toml")
endif()
project(Semblance VERSION ${CMAKE_MATCH_1} LANGUAGES CXX)

include(CMakePackageConfigHelpers)

add_library(semblance STATIC native/src/semblance.cpp native/src/random.cpp native/src/state.cpp
                             native/src/outcomes.cpp)
add_library(Semblance::semblance ALIAS semblance)
target_compile_features(semblance PUBLIC cxx_std_20)
target_include_directories(semblance PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/native/include>
  $<INSTALL_INTERFACE:include>
)
set_target_properties(semblance PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(WIN32)
  set_target_properties(semblance PROPERTIES OUTPUT_NAME Semblance)
endif()
if(MSVC)
  set_property(TARGET semblance PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL"
  )
  target_compile_options(semblance PRIVATE /fp:precise /EHsc)
else()
  target_compile_options(semblance PRIVATE -ffp-contract=off -Wall -Wextra)
endif()

install(TARGETS semblance EXPORT SemblanceTargets ARCHIVE DESTINATION lib)
install(DIRECTORY native/include/ DESTINATION include)

set(package_dir lib/cmake/Semblance)
write_basic_package_version_file(SemblanceConfigVersion.cmake COMPATIBILITY SameMinorVersion)
install(EXPORT SemblanceTargets
  NAMESPACE Semblance::
  FILE SemblanceConfig.cmake
  DESTINATION ${package_dir}
)
install(FILES LICENSE "${CMAKE_CURRENT_BINARY_DIR}/SemblanceConfigVersion.cmake"
  DESTINATION ${package_dir}
)

if(PROJECT_IS_TOP_LEVEL)
  include(CTest)
endif()
if(PROJECT_IS_TOP_LEVEL AND BUILD_TESTING)
  add_executable(semblance_benchmark EXCLUDE_FROM_ALL scripts/benchmark.cpp)
  target_link_libraries(semblance_benchmark PRIVATE Semblance::semblance)

  add_executable(semblance_check tests/native.cpp)
  target_link_libraries(semblance_check PRIVATE Semblance::semblance)
  add_test(NAME state COMMAND semblance_check)

  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  add_test(NAME reference
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.py"
            $<TARGET_FILE:semblance_check>
  )
endif()
