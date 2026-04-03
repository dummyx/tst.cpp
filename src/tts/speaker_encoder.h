#ifndef QWEN3_SPEECH_TTS_SPEAKER_ENCODER_H
#define QWEN3_SPEECH_TTS_SPEAKER_ENCODER_H

#include "qwen3_speech/status.h"
#include "qwen3_speech/audio_buffer.h"
#include "qwen3_speech/tts.h"
#include "qwen3_speech/model_manifest.h"
#include "qwen3_speech/backend.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace qwen3_speech {

class SpeakerEncoder {
public:
    SpeakerEncoder() = default;
    ~SpeakerEncoder() = default;

    // Non-copyable, movable.
    SpeakerEncoder(const SpeakerEncoder &) = delete;
    SpeakerEncoder &operator=(const SpeakerEncoder &) = delete;
    SpeakerEncoder(SpeakerEncoder &&) = default;
    SpeakerEncoder &operator=(SpeakerEncoder &&) = default;

    /// Load encoder weights from the manifest / backend.
    Status load(const ModelManifest &manifest, BackendContext *backend);

    Result<SpeakerEmbedding> extract(const AudioBuffer &audio);

    bool is_loaded() const { return loaded_; }
    int32_t embedding_dim() const { return embedding_dim_; }

    /// Serialize a speaker embedding to a binary buffer (float array).
    static Result<std::vector<uint8_t>> serialize(const SpeakerEmbedding &embed);
    static Result<SpeakerEmbedding> deserialize(const uint8_t *data, size_t size);

private:
    bool loaded_ = false;
    int32_t embedding_dim_ = 512;
    BackendContext *backend_ = nullptr;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_TTS_SPEAKER_ENCODER_H
