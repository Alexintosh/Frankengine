cmake_minimum_required(VERSION 3.24)
project(inkling_comm VERSION 0.1 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_path(IBVERBS_INCLUDE_DIR infiniband/verbs.h)
find_library(IBVERBS_LIBRARY ibverbs)

set(INKLING_COMM_CUDA_ARCHITECTURES "121a" CACHE STRING "CUDA architectures for libinkling_comm")
option(INKLING_COMM_BUILD_TOOLS "Build standalone communication qualification tools" ${PROJECT_IS_TOP_LEVEL})

# CMake 3.28's CUDA_ARCHITECTURES parser does not accept the 'a' suffix.
function(inkling_comm_set_architectures target)
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES OFF)
    foreach(arch IN LISTS INKLING_COMM_CUDA_ARCHITECTURES)
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${arch},code=sm_${arch}>")
    endforeach()
endfunction()

add_library(inkling_comm STATIC
    src/comm_backend.cpp
    src/intra_node_bootstrap.cpp
    src/p2p_backend.cu
    src/nvls_backend.cu
)
add_library(inkling_comm::inkling_comm ALIAS inkling_comm)
target_include_directories(inkling_comm PUBLIC include)
target_compile_features(inkling_comm PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_link_libraries(inkling_comm PUBLIC CUDA::cudart PRIVATE CUDA::cuda_driver Threads::Threads)
set_target_properties(inkling_comm PROPERTIES POSITION_INDEPENDENT_CODE ON)
inkling_comm_set_architectures(inkling_comm)

if(IBVERBS_INCLUDE_DIR AND IBVERBS_LIBRARY)
    target_sources(inkling_comm PRIVATE src/roce_uma_backend.cu src/roce_uma_rdma.cpp)
    target_include_directories(inkling_comm PRIVATE "${IBVERBS_INCLUDE_DIR}")
    target_link_libraries(inkling_comm PRIVATE "${IBVERBS_LIBRARY}")
    target_compile_definitions(inkling_comm PRIVATE INKLING_COMM_HAS_IBVERBS=1)
endif()

if(INKLING_COMM_BUILD_TOOLS)
    enable_testing()
    target_compile_definitions(inkling_comm PRIVATE INKLING_COMM_TEST_HOOKS)
    set(comm_tools test_comm_tpN)
    if(IBVERBS_INCLUDE_DIR AND IBVERBS_LIBRARY)
        list(APPEND comm_tools test_uma_visibility bench_roce_uma_graph test_comm_backend)
    endif()
    foreach(tool IN LISTS comm_tools)
        add_executable(${tool} tools/${tool}.cu)
        target_link_libraries(${tool} PRIVATE inkling_comm::inkling_comm Threads::Threads)
        inkling_comm_set_architectures(${tool})
        target_compile_features(${tool} PRIVATE cuda_std_17)
    endforeach()
    add_executable(test_intra_node_bootstrap tools/test_intra_node_bootstrap.cpp src/intra_node_bootstrap.cpp)
    target_include_directories(test_intra_node_bootstrap PRIVATE include src "${CUDAToolkit_INCLUDE_DIRS}")
    target_compile_features(test_intra_node_bootstrap PRIVATE cxx_std_17)
    target_link_libraries(test_intra_node_bootstrap PRIVATE Threads::Threads)
    add_test(NAME test_intra_node_bootstrap COMMAND test_intra_node_bootstrap)
    add_test(NAME test_comm_tpN COMMAND test_comm_tpN)
    set_tests_properties(test_comm_tpN PROPERTIES
        SKIP_RETURN_CODE 77
        ENVIRONMENT "CUDA_DEVICE_MAX_CONNECTIONS=32")
endif()
