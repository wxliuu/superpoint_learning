cmake_minimum_required(VERSION 3.14)
project(superpoint_desc_demo CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Path to ONNX Runtime prebuilt package
set(ORT_ROOT "/root/dev/superpoint_learning/common/onnxruntime-linux-x64-1.20.1")
set(ORT_LIB_DIR "${ORT_ROOT}/lib64")

find_package(OpenCV REQUIRED)

add_executable(desc_kp_demo src/desc_kp_demo.cpp)

target_include_directories(desc_kp_demo PRIVATE
    ${ORT_ROOT}/include
    ${ORT_ROOT}/include/onnxruntime
)

target_link_directories(desc_kp_demo PRIVATE
    ${ORT_LIB_DIR}
)

target_link_libraries(desc_kp_demo PRIVATE
    onnxruntime
    ${OpenCV_LIBS}
    pthread
)

set_target_properties(desc_kp_demo PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    BUILD_RPATH ${ORT_LIB_DIR}
    INSTALL_RPATH ${ORT_LIB_DIR}
)

# Match & descriptor demo (desc-only ONNX)
add_executable(match_point_with_descriptor_onnx
    src/match_point_with_descriptor_onnx.cpp
    src/DescOnlyOnnxRunner.cpp
    src/Matcher.cpp
)

target_include_directories(match_point_with_descriptor_onnx PRIVATE
    ${ORT_ROOT}/include
    ${ORT_ROOT}/include/onnxruntime
)

target_link_directories(match_point_with_descriptor_onnx PRIVATE
    ${ORT_LIB_DIR}
)

target_link_libraries(match_point_with_descriptor_onnx PRIVATE
    onnxruntime
    ${OpenCV_LIBS}
    pthread
)

set_target_properties(match_point_with_descriptor_onnx PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    BUILD_RPATH ${ORT_LIB_DIR}
    INSTALL_RPATH ${ORT_LIB_DIR}
)
