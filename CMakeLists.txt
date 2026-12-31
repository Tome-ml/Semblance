cmake_minimum_required(VERSION 3.22)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS pyproject.toml)
file(STRINGS pyproject.toml package_version REGEX "^version = ")
if(NOT package_version MATCHES "^version = \"((0|[1-9][0-9]*)[.](0|[1-9][0-9]*)[.](0|[1-9][0-9]*))\"$")
  message(FATAL_ERROR "Expected a stable major.minor.patch version in pyproject.toml")
endif()
project(Semblance VERSION ${CMAKE_MATCH_1} LANGUAGES CXX)

include(CMakePackageConfigHelpers)

add_library(semblance STATIC
  native/src/agent.cpp
  native/src/character.cpp
  native/src/physiology.cpp
  native/src/decisions.cpp
  native/src/social.cpp
  native/src/adaptation.cpp
  native/src/learning.cpp
  native/src/outcomes.cpp
  native/src/random.cpp
  native/src/state.cpp
  native/src/restore.cpp
  native/src/internal.hpp
  native/src/serialization.hpp
)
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
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND MSVC_VERSION GREATER_EQUAL 1943)
    # Release objects carry the absolute build directory even without a PDB
    cmake_path(NATIVE_PATH CMAKE_CURRENT_BINARY_DIR build_path)
    target_compile_options(semblance PRIVATE
      "$<$<CONFIG:Release>:/experimental:deterministic>"
      "$<$<CONFIG:Release>:/pathmap:${build_path}=.>"
    )
  endif()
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
  add_executable(semblance_benchmark EXCLUDE_FROM_ALL benchmarks/benchmark.cpp)
  target_link_libraries(semblance_benchmark PRIVATE Semblance::semblance)

  add_executable(semblance_check
    tests/native/main.cpp
    tests/native/character.cpp
    tests/native/decisions.cpp
    tests/native/social.cpp
    tests/native/adaptation.cpp
    tests/native/state.cpp
    tests/native/checks.hpp
    tests/parity/scenarios.cpp
  )
  target_link_libraries(semblance_check PRIVATE Semblance::semblance)
  add_test(NAME state COMMAND semblance_check)

  find_package(Python3 3.12 REQUIRED COMPONENTS Interpreter)
  add_test(NAME reference
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/parity/compare.py"
            $<TARGET_FILE:semblance_check>
  )
endif()

option(SEMBLANCE_PYTHON "Build the optional CPython extension" OFF)
if(SEMBLANCE_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind 2.13.0 EXACT CONFIG REQUIRED)
  nanobind_add_module(_semblance_native NB_STATIC NOMINSIZE
    native/python/module.cpp
    native/python/conversions.cpp
    native/python/records.cpp
    native/python/state.cpp
    native/python/bindings.hpp
  )
  target_link_libraries(_semblance_native PRIVATE Semblance::semblance)
  target_compile_definitions(_semblance_native PRIVATE SEMBLANCE_VERSION="${PROJECT_VERSION}")
  if(NOT MSVC)
    target_compile_options(_semblance_native PRIVATE -ffp-contract=off)
  endif()
  install(TARGETS _semblance_native LIBRARY DESTINATION . COMPONENT python)
endif()

option(SEMBLANCE_BUILD_GODOT "Build the optional Godot GDExtension" OFF)
if(SEMBLANCE_BUILD_GODOT)
  add_subdirectory(integrations/godot)
endif()
