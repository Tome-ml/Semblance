cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(SemblanceGodot LANGUAGES CXX)
  find_package(Semblance CONFIG REQUIRED)
  set(runtime_license "${Semblance_DIR}/LICENSE")
  if(NOT EXISTS "${runtime_license}")
    set(runtime_license "${Semblance_DIR}/../../../LICENSE")
  endif()
else()
  set(runtime_license "${Semblance_SOURCE_DIR}/LICENSE")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
  message(FATAL_ERROR "The Semblance addon requires x86_64")
endif()
if(WIN32)
  set(platform windows)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(platform linux)
else()
  message(FATAL_ERROR "The Semblance addon supports Linux and Windows")
endif()

set(GODOT_CPP_DIR "" CACHE PATH "Local godot-cpp 10.0.1 source directory")
set(GODOT_EXECUTABLE "" CACHE FILEPATH "Godot 4.7.2 executable for headless tests")
if(CMAKE_BUILD_TYPE STREQUAL "Release")
  set(GODOTCPP_TARGET template_release CACHE STRING "Godot build target")
endif()
set(GODOTCPP_API_VERSION "4.7" CACHE STRING "Godot API version" FORCE)
set(GODOTCPP_DISABLE_EXCEPTIONS OFF CACHE BOOL "Use C++ exceptions" FORCE)
set(GODOTCPP_BUILD_PROFILE "${CMAKE_CURRENT_SOURCE_DIR}/build_profile.json" CACHE FILEPATH
    "Required Godot types" FORCE)
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL" CACHE STRING
      "Match the runtime SDK")
  set(GODOTCPP_USE_STATIC_CPP OFF CACHE BOOL "Use the SDK runtime")
endif()
if(GODOT_CPP_DIR)
  add_subdirectory("${GODOT_CPP_DIR}" godot-cpp EXCLUDE_FROM_ALL)
else()
  include(FetchContent)
  FetchContent_Declare(godot-cpp
    GIT_REPOSITORY https://github.com/godotengine/godot-cpp.git
    GIT_TAG 7d69bf214ce5f4bd2a75ce9047f606bdd536e679
    GIT_SUBMODULES ""
  )
  FetchContent_MakeAvailable(godot-cpp)
endif()
get_target_property(cpp_source godot-cpp SOURCE_DIR)
set_target_properties(godot-cpp PROPERTIES PDB_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")

add_library(semblance_godot SHARED src/module.cpp src/resources.cpp src/runtime.cpp src/records.cpp)
target_link_libraries(semblance_godot PRIVATE Semblance::semblance godot::cpp)
set_target_properties(semblance_godot PROPERTIES
  PREFIX "" CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN TRUE
  OUTPUT_NAME "semblance.${platform}.$<IF:$<CONFIG:Debug>,debug,release>.x86_64"
)
if(MSVC)
  target_compile_options(semblance_godot PRIVATE /EHsc /fp:precise)
else()
  target_compile_options(semblance_godot PRIVATE -ffp-contract=off)
  target_link_options(semblance_godot PRIVATE -Wl,--exclude-libs,ALL)
endif()

set(addon addons/semblance)
set(descriptor "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/semblance.gdextension")
file(GENERATE OUTPUT "${descriptor}" CONTENT
"[configuration]
entry_symbol = \"semblance_init\"
compatibility_minimum = \"4.7\"
compatibility_maximum = \"4.7.2\"

[libraries]
${platform}.x86_64 = \"./bin/$<TARGET_FILE_NAME:semblance_godot>\"
")
install(TARGETS semblance_godot
  RUNTIME DESTINATION ${addon}/bin COMPONENT godot
  LIBRARY DESTINATION ${addon}/bin COMPONENT godot)
install(FILES "${descriptor}" "${runtime_license}" DESTINATION ${addon} COMPONENT godot)
install(FILES "${cpp_source}/LICENSE.md" DESTINATION ${addon} COMPONENT godot
        RENAME godot-cpp-LICENSE.md)

# Register at startup to avoid a crash during first-time editor discovery
install(CODE [[
  set(project "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}")
  if(EXISTS "${project}/project.godot")
    set(cache "${project}/.godot/extension_list.cfg")
    set(extension "res://addons/semblance/semblance.gdextension")
    set(extensions "")
    if(EXISTS "${cache}")
      file(STRINGS "${cache}" extensions)
    endif()
    list(FIND extensions "${extension}" index)
    if(index EQUAL -1)
      file(MAKE_DIRECTORY "${project}/.godot")
      file(APPEND "${cache}" "\n${extension}\n")
    endif()
  endif()
]] COMPONENT godot)

if(GODOT_EXECUTABLE)
  enable_testing()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_executable(semblance_reference tests/reference.cpp)
  target_link_libraries(semblance_reference PRIVATE Semblance::semblance)
  add_test(NAME godot COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/run.py"
           "${CMAKE_COMMAND}" "${CMAKE_BINARY_DIR}" "$<CONFIG>" "${GODOT_EXECUTABLE}"
           "$<TARGET_FILE:semblance_reference>")
endif()
