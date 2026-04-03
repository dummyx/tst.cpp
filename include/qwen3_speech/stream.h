#ifndef QWEN3_SPEECH_STREAM_H
#define QWEN3_SPEECH_STREAM_H

#include "status.h"
#include "audio_buffer.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qwen3_speech_event_type {
    QWEN3_SPEECH_EVENT_NONE              = 0,
    QWEN3_SPEECH_EVENT_STARTED           = 1,
    QWEN3_SPEECH_EVENT_AUDIO_CHUNK       = 2,
    QWEN3_SPEECH_EVENT_PROGRESS          = 3,
    QWEN3_SPEECH_EVENT_WARNING           = 4,
    QWEN3_SPEECH_EVENT_FINISHED          = 5,
    QWEN3_SPEECH_EVENT_CANCELLED         = 6,
    QWEN3_SPEECH_EVENT_FAILED            = 7,
    QWEN3_SPEECH_EVENT_PARTIAL_RESULT    = 8,
    QWEN3_SPEECH_EVENT_FINAL_RESULT      = 9,
    QWEN3_SPEECH_EVENT_UTTERANCE_BOUNDARY = 10,
} qwen3_speech_event_type_t;

typedef struct qwen3_speech_event {
    uint32_t struct_size;
    qwen3_speech_event_type_t type;
    /* Audio chunk data (valid for AUDIO_CHUNK events) */
    const float *audio_data;
    uint32_t audio_sample_count;
    /* Text data (valid for PARTIAL_RESULT/FINAL_RESULT events) */
    const char *text;
    /* Progress (0.0 - 1.0, valid for PROGRESS events) */
    float progress;
    /* Error message (valid for FAILED/WARNING events) */
    const char *message;
} qwen3_speech_event_t;

static inline qwen3_speech_event_t qwen3_speech_event_default(void) {
    qwen3_speech_event_t e;
    e.struct_size = sizeof(qwen3_speech_event_t);
    e.type = QWEN3_SPEECH_EVENT_NONE;
    e.audio_data = 0;
    e.audio_sample_count = 0;
    e.text = 0;
    e.progress = 0.0f;
    e.message = 0;
    return e;
}

#ifdef __cplusplus
}
#endif

#endif /* QWEN3_SPEECH_STREAM_H */
