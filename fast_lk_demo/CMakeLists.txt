cmake_minimum_required(VERSION 3.10)
project(fast_lk_demo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTS "Build tests" OFF)

find_package(OpenCV REQUIRED)

add_executable(fast_lk_demo src/main.cpp)
target_include_directories(fast_lk_demo PRIVATE ${OpenCV_INCLUDE_DIRS} include)
target_link_libraries(fast_lk_demo PRIVATE ${OpenCV_LIBS})

target_compile_options(fast_lk_demo PRIVATE -Wall -Wextra -Wpedantic)

add_executable(fast_test src/optical_flow_test.cpp)
target_link_libraries(fast_test PRIVATE ${OpenCV_LIBS})

# Optional custom target to run demo
add_custom_target(run_demo
    COMMAND $<TARGET_FILE:fast_lk_demo>
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    DEPENDS fast_lk_demo)
