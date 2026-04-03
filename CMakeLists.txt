cmake_minimum_required(VERSION 3.16)
project(qwen3_speech
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default hidden visibility for shared builds
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

# ── Options ──────────────────────────────────────────────────────────────────
option(QWEN3_SPEECH_BUILD_TESTS   "Build test suite"               ON)
option(QWEN3_SPEECH_BUILD_CLI     "Build CLI tools"                ON)
option(QWEN3_SPEECH_BUILD_GODOT   "Build Godot GDExtension"        OFF)
option(QWEN3_SPEECH_BUILD_SHARED  "Build shared library"           OFF)
option(QWEN3_SPEECH_ENABLE_GGML   "Enable GGML backend"            ON)
option(QWEN3_SPEECH_ENABLE_METAL  "Enable Metal backend"           OFF)
option(QWEN3_SPEECH_ENABLE_COREML "Enable CoreML backend"          OFF)
option(QWEN3_SPEECH_ENABLE_CUDA   "Enable CUDA backend"            OFF)
option(QWEN3_SPEECH_ENABLE_VULKAN "Enable Vulkan backend"          OFF)
option(QWEN3_SPEECH_ENABLE_ONNX   "Enable ONNX Runtime backend"    OFF)
option(QWEN3_SPEECH_ENABLE_MMAP   "Enable memory-mapped loading"   ON)
option(QWEN3_SPEECH_ENABLE_TIMING "Enable timing instrumentation"  OFF)

if(QWEN3_SPEECH_ENABLE_VULKAN AND NOT QWEN3_SPEECH_ENABLE_GGML)
    message(FATAL_ERROR
        "QWEN3_SPEECH_ENABLE_VULKAN requires QWEN3_SPEECH_ENABLE_GGML=ON")
endif()

if(QWEN3_SPEECH_ENABLE_VULKAN AND CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR
        "QWEN3_SPEECH_ENABLE_VULKAN requires CMake 3.19 or newer because ggml's Vulkan backend depends on find_package(Vulkan COMPONENTS glslc)")
endif()

# ── GGML ─────────────────────────────────────────────────────────────────────
if(QWEN3_SPEECH_ENABLE_GGML)
    # Allow override via -DQWEN3_SPEECH_GGML_DIR=/path/to/ggml
    if(NOT DEFINED QWEN3_SPEECH_GGML_DIR)
        # Check common locations
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
            set(QWEN3_SPEECH_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ggml")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/CMakeLists.txt")
            set(QWEN3_SPEECH_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml")
        else()
            message(FATAL_ERROR "GGML not found. Set QWEN3_SPEECH_GGML_DIR or place ggml in repo root / third_party/")
        endif()
    endif()
    message(STATUS "Using GGML from: ${QWEN3_SPEECH_GGML_DIR}")

    # Configure ggml options before add_subdirectory
    set(GGML_STANDALONE OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)

    if(QWEN3_SPEECH_ENABLE_METAL)
        set(GGML_METAL ON CACHE BOOL "" FORCE)
    else()
        set(GGML_METAL OFF CACHE BOOL "" FORCE)
    endif()

    if(QWEN3_SPEECH_ENABLE_CUDA)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
    else()
        set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    endif()

    if(QWEN3_SPEECH_ENABLE_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    else()
        set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    endif()

    add_subdirectory("${QWEN3_SPEECH_GGML_DIR}" ggml EXCLUDE_FROM_ALL)
endif()

# ── Compile definitions ──────────────────────────────────────────────────────
set(QWEN3_SPEECH_COMPILE_DEFS "")
if(QWEN3_SPEECH_ENABLE_GGML)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_GGML=1)
endif()
if(QWEN3_SPEECH_ENABLE_METAL)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_METAL=1)
endif()
if(QWEN3_SPEECH_ENABLE_COREML)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_COREML=1)
endif()
if(QWEN3_SPEECH_ENABLE_CUDA)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_CUDA=1)
endif()
if(QWEN3_SPEECH_ENABLE_VULKAN)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_VULKAN=1)
endif()
if(QWEN3_SPEECH_ENABLE_ONNX)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_ONNX=1)
endif()
if(QWEN3_SPEECH_ENABLE_MMAP)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_MMAP=1)
endif()
if(QWEN3_SPEECH_ENABLE_TIMING)
    list(APPEND QWEN3_SPEECH_COMPILE_DEFS QWEN3_SPEECH_TIMING=1)
endif()

# ── Source tree ──────────────────────────────────────────────────────────────
add_subdirectory(src)

if(QWEN3_SPEECH_BUILD_CLI)
    add_subdirectory(cli)
endif()

if(QWEN3_SPEECH_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(QWEN3_SPEECH_BUILD_GODOT)
    add_subdirectory(bindings/godot)
endif()

# ── Install ──────────────────────────────────────────────────────────────────
include(GNUInstallDirs)

install(DIRECTORY include/qwen3_speech
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    FILES_MATCHING PATTERN "*.h"
)

# Install core and C API libraries.
# NOTE: We do NOT use EXPORT for these targets because they have PRIVATE
# dependencies (like ggml) that are not part of our export set.
# The package config file handles linking externally instead.
install(TARGETS qwen3_speech_core qwen3_speech_c
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Export targets for build-tree consumption (not for install export).
# The install-time package config uses a simple approach that doesn't
# require transitive dependency tracking.

# Version config
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_speech_config_version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

configure_file(
    cmake/qwen3_speech_config.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_speech_config.cmake"
    @ONLY
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_speech_config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/qwen3_speech_config_version.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/qwen3_speech
)
