#include "thread_pool.h"

#include <thread>

namespace qwen3_speech {

ThreadPool::ThreadPool(int32_t n_threads) {
    if (n_threads <= 0) {
        n_threads = static_cast<int32_t>(std::thread::hardware_concurrency());
        if (n_threads <= 0) {
            n_threads = 4;
        }
    }

    workers_.reserve(static_cast<size_t>(n_threads));
    for (int32_t i = 0; i < n_threads; ++i) {
        workers_.emplace_back([this]() {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    cond_.wait(lock, [this]() {
                        return stopped_ || !tasks_.empty();
                    });
                    if (stopped_ && tasks_.empty()) {
                        return;
                    }
                    task = std::move(tasks_.front());
                    tasks_.pop();
                }
                try {
                    task();
                } catch (const std::exception &e) {
                    (void)e; // Worker must not propagate exceptions.
                } catch (...) {
                    // Swallow unknown exceptions to keep the pool alive.
                }
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
    }
    cond_.notify_all();
    for (auto &w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

} // namespace qwen3_speech
