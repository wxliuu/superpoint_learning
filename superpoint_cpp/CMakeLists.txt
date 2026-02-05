cmake_minimum_required(VERSION 3.10)
project(superpoint_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# ONNX Runtime
set(ONNXRUNTIME_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../common/onnxruntime-linux-x64-gpu-1.19.2)
include_directories(${ONNXRUNTIME_ROOT}/include)
link_directories(${ONNXRUNTIME_ROOT}/lib64)
set(ONNXRUNTIME_LIB onnxruntime)

set(SUPER_LIB_NAME "superpoint")
set(SUPER_SRCS
    src/SuperPointOnnx.cpp
    src/Matcher.cpp
    src/LightGlueOnnx.cpp
    )

add_library(${SUPER_LIB_NAME} ${SUPER_SRCS})
# target_link_libraries(${SUPER_LIB_NAME} PUBLIC ${ONNXRUNTIME_LIB} ${OpenCV_LIBS})
target_link_libraries(${SUPER_LIB_NAME} PUBLIC ${ONNXRUNTIME_LIB})
set_property(TARGET ${SUPER_LIB_NAME} PROPERTY POSITION_INDEPENDENT_CODE ON)

add_executable(superpoint_match
    src/main.cpp
    src/SuperPointOnnx.cpp
    src/Matcher.cpp)

target_compile_options(superpoint_match PRIVATE -O3 -Wall -Wextra -Wno-unknown-pragmas)

target_link_libraries(superpoint_match
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB})

# RPATH so the binary can find onnxruntime.so in-place
set_target_properties(superpoint_match PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib64"
    INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib64")


# Example: match points with descriptors
add_executable(match_point_with_descriptor
    src/match_point_with_descriptor.cpp
)

target_link_libraries(match_point_with_descriptor
    ${OpenCV_LIBS}
    ${SUPER_LIB_NAME}
)

set_target_properties(match_point_with_descriptor PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib64"
    INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib64")

# Example: match points with LightGlue
add_executable(match_point_with_lightglue
    src/match_point_with_lightglue.cpp
)

target_link_libraries(match_point_with_lightglue
    ${OpenCV_LIBS}
    ${SUPER_LIB_NAME}
)

set_target_properties(match_point_with_lightglue PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib64"
    INSTALL_RPATH "${ONNXRUNTIME_ROOT}/lib64")
