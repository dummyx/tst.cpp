#ifndef QWEN3_SPEECH_TOKENIZER_H
#define QWEN3_SPEECH_TOKENIZER_H

#include "status.h"
#include "audio_buffer.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handles for C API */
typedef struct qwen3_speech_audio_tokenizer *qwen3_speech_audio_tokenizer_t;

typedef struct qwen3_speech_audio_tokenizer_params {
    uint32_t struct_size;
    int32_t  n_threads;
} qwen3_speech_audio_tokenizer_params_t;

static inline qwen3_speech_audio_tokenizer_params_t
qwen3_speech_audio_tokenizer_default_params(void) {
    qwen3_speech_audio_tokenizer_params_t p;
    p.struct_size = sizeof(p);
    p.n_threads   = 0;
    return p;
}

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <memory>
#include <vector>
#include <string>

namespace qwen3_speech {

class AudioTokenizer {
public:
    virtual ~AudioTokenizer() = default;

    virtual Result<std::vector<int32_t>> encode(const AudioBuffer &audio) = 0;
    virtual Result<AudioBuffer> decode(const int32_t *codes, size_t count) = 0;

    virtual int32_t codebook_size() const = 0;
    virtual int32_t sample_rate() const = 0;
};

class TextTokenizer {
public:
    virtual ~TextTokenizer() = default;

    virtual Result<std::vector<int32_t>> encode(const std::string &text,
                                                 const std::string &language = "") = 0;
    virtual Result<std::string> decode(const int32_t *tokens, size_t count) = 0;
    virtual int32_t vocab_size() const = 0;

    virtual int32_t bos_token() const = 0;
    virtual int32_t eos_token() const = 0;
    virtual int32_t pad_token() const = 0;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_TOKENIZER_H */
