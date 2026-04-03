#ifndef QWEN3_SPEECH_COMMON_THREAD_POOL_H
#define QWEN3_SPEECH_COMMON_THREAD_POOL_H

#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace qwen3_speech {

/// Simple fixed-size thread pool for parallel inference work.
///
/// Thread-safety: thread-safe (all public methods may be called concurrently).
class ThreadPool {
public:
    /// Create a pool with the given number of threads.
    /// If n_threads == 0, uses hardware_concurrency().
    explicit ThreadPool(int32_t n_threads = 0);

    /// Destructor: waits for all outstanding work to finish, then joins.
    ~ThreadPool();

    // Non-copyable, non-movable.
    ThreadPool(const ThreadPool &) = delete;
    ThreadPool &operator=(const ThreadPool &) = delete;

    /// Enqueue a callable for execution by the pool.
    /// Returns a future that will hold the result.
    template <typename F>
    auto enqueue(F &&f) -> std::future<decltype(f())> {
        using ReturnType = decltype(f());
        auto task = std::make_shared<std::packaged_task<ReturnType()>>(
            std::forward<F>(f));
        auto future = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopped_) {
                throw std::runtime_error("enqueue on stopped ThreadPool");
            }
            tasks_.emplace([task]() { (*task)(); });
        }
        cond_.notify_one();
        return future;
    }

    /// Returns the number of worker threads.
    int32_t size() const { return static_cast<int32_t>(workers_.size()); }

private:
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    mutable std::mutex mutex_;
    std::condition_variable cond_;
    bool stopped_ = false;
};

} // namespace qwen3_speech

#endif // QWEN3_SPEECH_COMMON_THREAD_POOL_H
