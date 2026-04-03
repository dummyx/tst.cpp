# ── Core library (static or shared) ──────────────────────────────────────────

set(QWEN3_COMMON_SOURCES
    common/status.cpp
    common/logging.cpp
    common/audio_format.cpp
    common/resampler.cpp
    common/model_manifest.cpp
    common/mmap_file.cpp
    common/thread_pool.cpp
    common/cancellation.cpp
    common/progress.cpp
)

set(QWEN3_RUNTIME_SOURCES
    runtime/backend_registry.cpp
    runtime/backend_selector.cpp
)

if(QWEN3_SPEECH_ENABLE_GGML)
    list(APPEND QWEN3_RUNTIME_SOURCES runtime/ggml/ggml_backend.cpp)
endif()

if(QWEN3_SPEECH_ENABLE_GGML AND QWEN3_SPEECH_ENABLE_VULKAN)
    list(APPEND QWEN3_RUNTIME_SOURCES runtime/ggml/ggml_vulkan_backend.cpp)
endif()

set(QWEN3_TTS_SOURCES
    tts/text_tokenizer.cpp
    tts/speaker_encoder.cpp
    tts/transformer.cpp
    tts/vocoder.cpp
    tts/prompt_builder.cpp
    tts/tts_pipeline.cpp
    tts/tts_stream_session.cpp
    tts/audio_tokenizer.cpp
)

set(QWEN3_ASR_SOURCES
    asr/mel_spectrogram.cpp
    asr/audio_encoder.cpp
    asr/text_decoder.cpp
    asr/audio_injection.cpp
    asr/asr_pipeline.cpp
    asr/asr_stream_session.cpp
    asr/forced_aligner.cpp
    asr/ref_impl/adapter.cpp
    asr/ref_impl/stream_session.cpp
    asr/ref_impl/audio_encoder.cpp
    asr/ref_impl/text_decoder.cpp
    asr/ref_impl/gguf_loader.cpp
    asr/ref_impl/qwen3_asr.cpp
    asr/ref_impl/audio_injection.cpp
    asr/ref_impl/mel_spectrogram.cpp
)

set(QWEN3_ALL_CORE_SOURCES
    ${QWEN3_COMMON_SOURCES}
    ${QWEN3_RUNTIME_SOURCES}
    ${QWEN3_TTS_SOURCES}
    ${QWEN3_ASR_SOURCES}
)

if(QWEN3_SPEECH_BUILD_SHARED)
    add_library(qwen3_speech_core SHARED ${QWEN3_ALL_CORE_SOURCES})
    target_compile_definitions(qwen3_speech_core PRIVATE QWEN3_SPEECH_BUILD_SHARED=1)
else()
    add_library(qwen3_speech_core STATIC ${QWEN3_ALL_CORE_SOURCES})
endif()

target_include_directories(qwen3_speech_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(qwen3_speech_core
    PUBLIC  ${QWEN3_SPEECH_COMPILE_DEFS}
)

if(QWEN3_SPEECH_ENABLE_GGML)
    target_link_libraries(qwen3_speech_core PRIVATE ggml)
    target_include_directories(qwen3_speech_core PRIVATE
        ${QWEN3_SPEECH_GGML_DIR}/include
    )
endif()

# Threads
find_package(Threads REQUIRED)
target_link_libraries(qwen3_speech_core PRIVATE Threads::Threads)

# ── C API library ────────────────────────────────────────────────────────────

set(QWEN3_C_API_SOURCES
    c_api/qwen3_speech_c.cpp
    c_api/qwen3_tts_c.cpp
    c_api/qwen3_asr_c.cpp
    c_api/qwen3_aligner_c.cpp
)

if(QWEN3_SPEECH_BUILD_SHARED)
    add_library(qwen3_speech_c SHARED ${QWEN3_C_API_SOURCES})
    target_compile_definitions(qwen3_speech_c PRIVATE QWEN3_SPEECH_BUILD_SHARED=1)
else()
    add_library(qwen3_speech_c STATIC ${QWEN3_C_API_SOURCES})
endif()

target_include_directories(qwen3_speech_c
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(qwen3_speech_c PRIVATE qwen3_speech_core)
