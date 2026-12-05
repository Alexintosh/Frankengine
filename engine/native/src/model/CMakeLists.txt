add_library(ingine_model STATIC
  weights.cpp
  state.cpp
  decoder.cpp
  tp_simulation.cu
  tp_runtime.cpp
  tp_head.cu
  runtime.cpp
  generator.cpp
  model_kernels.cu
)
# prefill (package Prefill) and the speculative loop (package Spec)
foreach(src prefill.cpp drafter.cpp spec.cpp dflash2.cu batch.cpp batch_drafter.cpp batch_dflash2.cu batch_engine.cpp)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${src})
    target_sources(ingine_model PRIVATE ${src})
  endif()
endforeach()
ingine_cuda_target(ingine_model)
ingine_internal_includes(ingine_model)
target_include_directories(ingine_model PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ingine_model PUBLIC
  ingine_core
  ingine_kernels_dense
  ingine_kernels_moe
  ingine_kernels_attn
  ingine_kernels_head
  nlohmann_json::nlohmann_json
  CUDA::cudart)
if(TARGET inkling_comm::inkling_comm)
  target_link_libraries(ingine_model PRIVATE inkling_comm::inkling_comm)
  target_compile_definitions(ingine_model PRIVATE INGINE_HAS_TP_COMM=1)
endif()
foreach(area prefill draft batch megakernel)
  if(TARGET ingine_kernels_${area})
    target_link_libraries(ingine_model PUBLIC ingine_kernels_${area})
  endif()
endforeach()
# the vision tower (image input); its matrix products use the prefill GEMM
if(TARGET ingine_kernels_vision AND TARGET ingine_kernels_prefill AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/vision.cpp)
  target_sources(ingine_model PRIVATE vision.cpp)
  target_link_libraries(ingine_model PUBLIC ingine_kernels_vision)
endif()
