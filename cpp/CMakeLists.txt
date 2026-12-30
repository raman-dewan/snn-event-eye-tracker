cmake_minimum_required(VERSION 3.16)
project(snn_eye_tracker_cpp VERSION 1.0.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SNN_NATIVE "Use all SIMD instructions of this computer's CPU" ON)
option(SNN_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)
option(SNN_WERROR "Treat compiler warnings as errors" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(snn src/events.cpp src/layers.cpp src/model_file.cpp src/tracker.cpp)
target_include_directories(snn PUBLIC include)
target_compile_options(snn PUBLIC -Wall -Wextra -Wpedantic -Wshadow)
if(SNN_NATIVE)
  target_compile_options(snn PUBLIC -march=native)
endif()
if(SNN_WERROR)
  target_compile_options(snn PUBLIC -Werror)
endif()
if(SNN_SANITIZE)
  target_compile_options(snn PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all)
  target_link_options(snn PUBLIC -fsanitize=address,undefined)
endif()

add_executable(snn_track apps/track.cpp)
target_link_libraries(snn_track PRIVATE snn)

add_executable(snn_bench apps/bench.cpp)
target_link_libraries(snn_bench PRIVATE snn)

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()
