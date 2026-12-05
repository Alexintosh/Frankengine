# Decode kernel tests against FP64 host oracles (synthetic weights at the model's shapes, < 1 GB of GPU memory).
ingine_add_test(NAME kernels_dense SOURCES test_dense.cpp LIBS ingine_kernels_dense GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_moe SOURCES test_moe.cpp LIBS ingine_kernels_moe GPU ORACLE TIMEOUT 600)
ingine_add_test(NAME kernels_attn SOURCES test_attn.cpp LIBS ingine_kernels_attn GPU ORACLE TIMEOUT 900)
ingine_add_test(NAME kernels_head SOURCES test_head.cpp LIBS ingine_kernels_head GPU ORACLE TIMEOUT 600)
# every output bit of the M-wide weight-streaming and sliding-attention kernels (~1 GB of GPU memory)
ingine_add_test(NAME kernels_bitlock SOURCES test_bitlock.cpp
  LIBS ingine_kernels_dense ingine_kernels_moe ingine_kernels_attn GPU TIMEOUT 600)

ingine_add_test(NAME test_tp2_kernels SOURCES test_tp2_kernels.cu LIBS ingine_model GPU MODEL TIMEOUT 900)
add_test(NAME kernels_tp2_ring_rollback COMMAND test_tp2_kernels --rollback-only)
set_tests_properties(kernels_tp2_ring_rollback PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 120)

ingine_add_test(NAME kernels_batch SOURCES test_batch.cpp
  LIBS ingine_kernels_dense ingine_kernels_attn GPU TIMEOUT 120)

ingine_add_test(NAME kernels_batch_reject_tp2 SOURCES test_batch_reject_tp2.cpp
  LIBS ingine_kernels_batch GPU TIMEOUT 120)

ingine_add_test(NAME kernels_tcgen05_desc SOURCES test_tcgen05_desc.cpp
  LIBS ingine_kernels_common TIMEOUT 30)

ingine_add_test(NAME bench_sm100_persistent SOURCES bench_sm100_persistent.cu
  LIBS ingine_kernels_common CUDA::cudart ARGS --mode all --iters 4 --verify GPU TIMEOUT 300)

ingine_add_test(NAME kernels_megakernel SOURCES test_megakernel.cpp
  LIBS ingine_model ingine_serve GPU MODEL TIMEOUT 900)
add_test(NAME kernels_megakernel_host COMMAND kernels_megakernel --host-only)
set_tests_properties(kernels_megakernel_host PROPERTIES TIMEOUT 30)
