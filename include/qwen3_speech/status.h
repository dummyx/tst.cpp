#ifndef QWEN3_SPEECH_STATUS_H
#define QWEN3_SPEECH_STATUS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum qwen3_speech_status {
    QWEN3_SPEECH_STATUS_OK                  = 0,
    QWEN3_SPEECH_STATUS_ERROR               = 1,
    QWEN3_SPEECH_STATUS_INVALID_ARGUMENT    = 2,
    QWEN3_SPEECH_STATUS_NOT_FOUND           = 3,
    QWEN3_SPEECH_STATUS_NOT_SUPPORTED       = 4,
    QWEN3_SPEECH_STATUS_OUT_OF_MEMORY       = 5,
    QWEN3_SPEECH_STATUS_IO_ERROR            = 6,
    QWEN3_SPEECH_STATUS_INVALID_MODEL       = 7,
    QWEN3_SPEECH_STATUS_BACKEND_ERROR       = 8,
    QWEN3_SPEECH_STATUS_CANCELLED           = 9,
    QWEN3_SPEECH_STATUS_ALREADY_IN_PROGRESS = 10,
    QWEN3_SPEECH_STATUS_END_OF_STREAM       = 11,
    QWEN3_SPEECH_STATUS_CAPABILITY_MISSING  = 12,
} qwen3_speech_status_t;

const char *qwen3_speech_status_string(qwen3_speech_status_t status);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <string>

namespace qwen3_speech {

class Status {
public:
    Status() : code_(QWEN3_SPEECH_STATUS_OK) {}
    explicit Status(qwen3_speech_status_t code, std::string message = "")
        : code_(code), message_(std::move(message)) {}

    static Status ok() { return Status(); }
    static Status error(std::string msg) {
        return Status(QWEN3_SPEECH_STATUS_ERROR, std::move(msg));
    }

    bool is_ok() const { return code_ == QWEN3_SPEECH_STATUS_OK; }
    explicit operator bool() const { return is_ok(); }

    qwen3_speech_status_t code() const { return code_; }
    const std::string &message() const { return message_; }

private:
    qwen3_speech_status_t code_;
    std::string message_;
};

template <typename T>
class Result {
public:
    Result(T value) : value_(std::move(value)), status_(Status::ok()) {}
    Result(Status status) : status_(std::move(status)) {}

    bool is_ok() const { return status_.is_ok(); }
    explicit operator bool() const { return is_ok(); }

    const T &value() const { return value_; }
    T &value() { return value_; }
    T take_value() { return std::move(value_); }

    const Status &status() const { return status_; }

private:
    T value_{};
    Status status_;
};

} // namespace qwen3_speech
#endif

#endif /* QWEN3_SPEECH_STATUS_H */
