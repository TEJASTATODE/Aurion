#pragma once

#include <condition_variable>
#include <cstddef>
#include <functional>
#include <future>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace aura {

// Fixed-size pool of worker threads.
// Do not call parallel_for() from a task of the same pool: it can deadlock.
class ThreadPool {
public:
    // 0 = one thread per hardware thread.
    explicit ThreadPool(std::size_t threads = 0);
    ~ThreadPool();  // finishes queued tasks, then joins

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const noexcept { return workers_.size(); }

    // The future rethrows any exception from the task.
    std::future<void> submit(std::function<void()> task);

    // Runs fn(begin, end) over chunks of [0, n) and blocks until all are done.
    // Rethrows the first exception.
    void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::queue<std::packaged_task<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable cv_;
    bool stopping_ = false;
};

}  // namespace aura
