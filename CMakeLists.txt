cmake_minimum_required(VERSION 3.14)
project(MyLLMEngine C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

add_subdirectory(ggml)
add_executable(engine main.cpp)

target_link_libraries(engine PRIVATE ggml)

target_include_directories(engine PRIVATE ggml/include)

# KV cache test, does not need the model file
add_executable(test_kv test_kv.cpp)
target_link_libraries(test_kv PRIVATE ggml)
target_compile_features(test_kv PRIVATE cxx_std_20)
