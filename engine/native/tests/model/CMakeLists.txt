ingine_add_test(NAME model_tp_layout SOURCES test_tp_layout.cpp)
ingine_add_test(NAME model_prompt_lookup SOURCES test_prompt_lookup.cpp)
ingine_add_test(NAME model_block16_kernels SOURCES test_block16_kernels.cpp LIBS ingine_model GPU TIMEOUT 300)
ingine_add_test(NAME model_data SOURCES test_model_data.cpp LIBS ingine_core)
# one real layer at a time (~1.1 GB of GPU memory)
ingine_add_test(NAME model_layer SOURCES test_layer.cpp LIBS ingine_model GPU MODEL TIMEOUT 600)
# the decode runtime (graphs, verify widths, rollback, pipelined steps, device-selected verify) and the Generator's
# stop/cancel/budget exactness on a synthetic model (< 2 GB of GPU memory)
ingine_add_test(NAME model_runtime SOURCES test_runtime.cpp LIBS ingine_model GPU TIMEOUT 600)
add_test(NAME model_runtime_batch COMMAND model_runtime --batch)
set_tests_properties(model_runtime_batch PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 120)
ingine_add_test(NAME model_kv_ring_fp8 SOURCES test_kv_ring_fp8.cpp LIBS ingine_model GPU TIMEOUT 300)
add_test(NAME model_kv_ring_layout COMMAND model_kv_ring_fp8 --layout)
add_test(NAME model_runtime_kv_ring_fp8 COMMAND model_runtime --kv-ring-fp8)
set_tests_properties(model_runtime_kv_ring_fp8 PROPERTIES LABELS gpu RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 900)
ingine_add_test(NAME model_dflash2_wave2 SOURCES test_batch_dflash2_wave2.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
add_test(NAME model_dflash2_buckets COMMAND model_dflash2_wave2 --shapes)
ingine_add_test(NAME model_dflash2_selector SOURCES test_dflash2_selector.cpp LIBS ingine_model
                GPU TIMEOUT 300)
add_test(NAME model_dflash2_env COMMAND model_dflash2_selector --env)
ingine_add_test(NAME model_dflash2_fused SOURCES test_dflash2_fused.cpp LIBS ingine_model
                GPU MODEL TIMEOUT 900)
# prompt checkpoints with speculative decoding on the full model (~22 GB of GPU memory)
ingine_add_test(NAME model_reuse SOURCES test_reuse.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
# full-model parity against the Python engine's goldens (tools/goldens_model.py); ~20 GB of GPU memory
if(TARGET ingine-validate)
  set(_validate ingine-validate --model-dir ${INGINE_TEST_MODEL_DIR} --golden ${PROJECT_SOURCE_DIR}/tests/golden/model)
  add_test(NAME model_parity COMMAND ${_validate})
  # exact greedy continuations only where the goldens have no near ties (long and FP8-cache cases flip at ties)
  set(_greedy_cases --cases kv16_chat,kv16_t300 --min-top1 1)
  add_test(NAME model_parity_generate COMMAND ${_validate} --generate ${_greedy_cases})
  add_test(NAME model_parity_spec COMMAND ${_validate} --generate --spec ${_greedy_cases})
  # long greedy paths of the Generator teacher-forced through a plain width-1 runtime: plain decoding exact;
  # speculative decoding as a rate over the four FP8-cache paths (12,000 tokens): single positions move by
  # several logits between kernel widths (30,000 tokens over all golden cases: 13-14 above 0.5 logits, 3 above
  # 2, in old and new verify kernels alike), a real bug moves most tokens
  add_test(NAME model_path COMMAND ${_validate} --path 1500 --cases abl_kv8_t300)
  add_test(NAME model_path_spec COMMAND ${_validate} --path 3000 --spec --cases abl_kv8 --max-gap-rate 15)
  set_tests_properties(model_parity model_parity_generate model_parity_spec model_path model_path_spec PROPERTIES
    LABELS "gpu;model" RESOURCE_LOCK gpu TIMEOUT 3600)
endif()
# image input on the full model: colours and text of images, prompt caches with images, an image over several
# prefill chunks (~22 GB of GPU memory)
if(TARGET ingine_serve AND TARGET ingine_kernels_vision)
  ingine_add_test(NAME model_vision SOURCES test_vision_generate.cpp LIBS ingine_model ingine_serve
                  LABELS vision GPU MODEL TIMEOUT 900)
endif()

ingine_add_test(NAME model_loopcd SOURCES test_loopcd.cpp LIBS ingine_model GPU ORACLE TIMEOUT 120)
add_test(NAME model_loopcd_ring_fp8 COMMAND model_loopcd --kv-ring-fp8)
set_tests_properties(model_loopcd_ring_fp8 PROPERTIES LABELS "gpu;model" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 900)
add_test(NAME model_loopcd_real COMMAND model_loopcd --real-model)
set_tests_properties(model_loopcd_real PROPERTIES LABELS "gpu;model" RESOURCE_LOCK gpu SKIP_RETURN_CODE 77 TIMEOUT 900)

ingine_add_test(NAME model_batch_admission SOURCES test_batch_admission.cpp LIBS ingine_model GPU MODEL TIMEOUT 900)
add_test(NAME model_batch_admission_draft COMMAND model_batch_admission --draft)
add_test(NAME model_batch_admission_dspark COMMAND model_batch_admission --dspark)
set_tests_properties(model_batch_admission_draft model_batch_admission_dspark PROPERTIES LABELS "gpu;model" RESOURCE_LOCK gpu
                     SKIP_RETURN_CODE 77 TIMEOUT 900)
