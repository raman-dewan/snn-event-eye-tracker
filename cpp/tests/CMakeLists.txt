find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()
include(GoogleTest)

add_executable(snn_tests test_events.cpp test_layers.cpp test_model_file.cpp test_tracker.cpp)
target_link_libraries(snn_tests PRIVATE snn GTest::gtest_main)
target_compile_definitions(snn_tests PRIVATE SNN_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
gtest_discover_tests(snn_tests NO_PRETTY_VALUES)
