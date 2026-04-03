# CLI tools

# ── qwen3-tts-cli ───────────────────────────────────────────────────────────
add_executable(qwen3-tts-cli qwen3-tts-cli/main.cpp)
target_link_libraries(qwen3-tts-cli PRIVATE qwen3_speech_c qwen3_speech_core)
target_compile_definitions(qwen3-tts-cli PRIVATE ${QWEN3_SPEECH_COMPILE_DEFS})
target_include_directories(qwen3-tts-cli PRIVATE ${CMAKE_SOURCE_DIR}/src)

# ── qwen3-asr-cli ───────────────────────────────────────────────────────────
add_executable(qwen3-asr-cli qwen3-asr-cli/main.cpp)
target_link_libraries(qwen3-asr-cli PRIVATE qwen3_speech_c qwen3_speech_core)
target_compile_definitions(qwen3-asr-cli PRIVATE ${QWEN3_SPEECH_COMPILE_DEFS})
target_include_directories(qwen3-asr-cli PRIVATE ${CMAKE_SOURCE_DIR}/src)

# ── qwen3-align-cli ─────────────────────────────────────────────────────────
add_executable(qwen3-align-cli qwen3-align-cli/main.cpp)
target_link_libraries(qwen3-align-cli PRIVATE qwen3_speech_c qwen3_speech_core)
target_compile_definitions(qwen3-align-cli PRIVATE ${QWEN3_SPEECH_COMPILE_DEFS})
target_include_directories(qwen3-align-cli PRIVATE ${CMAKE_SOURCE_DIR}/src)

# ── qwen3-speech-bench ──────────────────────────────────────────────────────
add_executable(qwen3-speech-bench qwen3-speech-bench/main.cpp)
target_link_libraries(qwen3-speech-bench PRIVATE qwen3_speech_c qwen3_speech_core)
target_compile_definitions(qwen3-speech-bench PRIVATE ${QWEN3_SPEECH_COMPILE_DEFS})
target_include_directories(qwen3-speech-bench PRIVATE ${CMAKE_SOURCE_DIR}/src)
