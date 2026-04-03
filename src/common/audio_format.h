#ifndef QWEN3_SPEECH_COMMON_AUDIO_FORMAT_H
#define QWEN3_SPEECH_COMMON_AUDIO_FORMAT_H

#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/status.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen3_speech {

// Read a WAV file into an AudioBuffer. Supports 16-bit integer and 32-bit float PCM.
Result<AudioBuffer> wav_read(const std::string &path);

// Read a WAV file from a memory buffer.
Result<AudioBuffer> wav_read_memory(const uint8_t *data, size_t size);

// Write an AudioBuffer to a WAV file as 32-bit float PCM.
Status wav_write(const std::string &path, const AudioBuffer &buffer);

// Write an AudioBuffer to a WAV file as 16-bit integer PCM.
Status wav_write_int16(const std::string &path, const AudioBuffer &buffer);

// Write an AudioBuffer to an in-memory WAV (32-bit float PCM).
Result<std::vector<uint8_t>> wav_write_memory(const AudioBuffer &buffer);

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_AUDIO_FORMAT_H
