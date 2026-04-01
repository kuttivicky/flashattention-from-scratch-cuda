cmake_minimum_required(VERSION 3.20)
project(FlashAttention CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75)  # GTX 1650 uses Turing architecture (compute capability 7.5)

# Find CUDA
find_package(CUDA REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)
include_directories(${CUDA_INCLUDE_DIRS})

# Source files
set(SOURCES
    src/flash_attention.cu
    src/main.cu
)

# Create executable
add_executable(flash_attention ${SOURCES})

# Link CUDA libraries
target_link_libraries(flash_attention ${CUDA_LIBRARIES} nvToolsExt)

# Compiler flags for better performance
if(CMAKE_COMPILER_IS_GNUCXX)
    target_compile_options(flash_attention PRIVATE -O3 -march=native)
endif()

# CUDA specific flags
set_target_properties(flash_attention PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 75
)

# Print GPU info
message(STATUS "CUDA Version: ${CUDA_VERSION}")
message(STATUS "CUDA Libraries: ${CUDA_LIBRARIES}")
