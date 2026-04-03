# Tests

# Use a simple test macro for now (no external test framework dependency).

# ── Unit tests ───────────────────────────────────────────────────────────────

add_executable(test_manifest unit/test_manifest.cpp)
target_link_libraries(test_manifest PRIVATE qwen3_speech_core)
target_include_directories(test_manifest PRIVATE ${CMAKE_SOURCE_DIR}/src)
add_test(NAME manifest COMMAND test_manifest)

add_executable(test_common unit/test_common.cpp)
target_link_libraries(test_common PRIVATE qwen3_speech_core)
target_include_directories(test_common PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(test_common PRIVATE ${QWEN3_SPEECH_COMPILE_DEFS})
add_test(NAME common COMMAND test_common)

add_executable(test_mel_spectrogram unit/test_mel_spectrogram.cpp)
target_link_libraries(test_mel_spectrogram PRIVATE qwen3_speech_core)
target_include_directories(test_mel_spectrogram PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME mel_spectrogram COMMAND test_mel_spectrogram)

add_executable(test_stage_fallbacks unit/test_stage_fallbacks.cpp)
target_link_libraries(test_stage_fallbacks PRIVATE qwen3_speech_core)
target_include_directories(test_stage_fallbacks PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME stage_fallbacks COMMAND test_stage_fallbacks)

add_executable(test_backend_selector unit/test_backend_selector.cpp)
target_link_libraries(test_backend_selector PRIVATE qwen3_speech_core)
target_include_directories(test_backend_selector PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/include)
add_test(NAME backend_selector COMMAND test_backend_selector)

add_executable(test_c_api unit/test_c_api.cpp)
target_link_libraries(test_c_api PRIVATE qwen3_speech_c qwen3_speech_core)
target_include_directories(test_c_api PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME c_api COMMAND test_c_api)

# ── Integration tests ───────────────────────────────────────────────────────

add_executable(test_tts_asr_roundtrip integration/test_tts_asr_roundtrip.cpp)
target_link_libraries(test_tts_asr_roundtrip PRIVATE qwen3_speech_c qwen3_speech_core)
target_include_directories(test_tts_asr_roundtrip PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME tts_asr_roundtrip COMMAND test_tts_asr_roundtrip)
